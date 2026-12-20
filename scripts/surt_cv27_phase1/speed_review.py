"""One matched epoch-8 speed arm, then paired scoring on the frozen dev panel."""
from collections import Counter, defaultdict
import math
from pathlib import Path
import time

from scipy.signal import resample_poly
import torch
from torch.nn.utils.rnn import pad_sequence

import ctc_control as ctc
import dev_review
import paired_review
import pilot_output_audit
import rnnt_fbank
from corpus import KEYS, waveform
from fit import Frontend
from phase_common import normalize_text, read, rows, sha, verify, write, write_rows


def sources(out):
    return [out / name for name in ("speed_review.py", "dev_review.py", "paired_review.py", "rnnt_fbank.py")]


class SpeedFrontend(Frontend):
    """Use the inherited clean batch path for every evaluation, including train monitoring."""

    def __init__(self, clips, factors):
        super().__init__(clips)
        self.factors = factors

    def training_batch(self, records, rng, limit):
        audio, factors = [], []
        for record in records:
            name = record["source_id"]
            if record["split"] != "train" or Path(name).name != name or not name.endswith(".mp3"):
                raise ValueError("Invalid training audio")
            samples, info = waveform(verify(self.clips / name, record["original_sha256"]))
            if samples is None or info["waveform_sha256"] != record["waveform_sha256"]:
                raise ValueError("Training waveform differs from the frozen source")
            factor = rng.choice(self.factors)
            # Guard short targets before resampling. Kaldifeat uses snip_edges=False.
            count = (len(samples) * 10 + factor - 1) // factor
            frames = (count + 80) // 160
            if ((frames - 7) // 2 + 1) // 2 < len(record["labels"]):
                factor = 10
            factors.append(factor)
            audio.append(samples)

        # Keep A's batch membership and 24s limit. Revert slow draws only as needed.
        def sample_count(i):
            return (len(audio[i]) * 10 + factors[i] - 1) // factors[i]

        budget = int(limit * 16000)
        for i in sorted((i for i, f in enumerate(factors) if f < 10), key=lambda i: -len(audio[i])):
            if sum(map(sample_count, range(len(audio)))) <= budget:
                break
            factors[i] = 10
        waves = [torch.from_numpy(x if f == 10 else resample_poly(x, 10, f))
                 for x, f in zip(audio, factors, strict=True)]
        # Each input waveform may have rounded up by less than one sample at 16 kHz.
        if sum(map(len, waves)) > budget + len(waves):
            raise ValueError("Perturbed batch exceeded the duration limit")
        features = self.fbank(waves)
        x = pad_sequence(features, batch_first=True, padding_value=math.log(1e-10)).to("cuda")
        lengths = torch.tensor([len(feature) for feature in features], device="cuda")
        if x.size(-1) != 80 or not torch.isfinite(x).all().item():
            raise ValueError("Invalid speed-perturbed features")
        return x, lengths, factors


def prepare(args, report, train, validation):
    cfg = report["policy"]["speed"]
    control = read(verify(args.rnnt / "rnnt-epoch8.json", cfg["control_report_sha256"]))
    dev = read(verify(args.dev_dir / "dev-review.json", cfg["dev_report_sha256"]))
    if (control["plan"] != report["plan"] or control["arm"] != "A"
            or control["identity"]["parent_checkpoint_sha256"] != report["identity"]["parent_checkpoint_sha256"]
            or control["parent_policy"] != report["parent_policy"]
            or control["history"][-1]["checkpoint"]["sha256"] != dev["checkpoints"]["A_final"]["sha256"]
            or dev["scorer"] != report["scorer"] or dev["test_scored"] or cfg["tenths"] != [9, 10, 11]):
        raise ValueError("Unexpected control, schedule or scoring protocol")
    panel, saved = fixed_panel(args.dev_dir, dev, cfg, train, validation)
    if rnnt_fbank.available(args.out, cfg["working_bytes"]) < 7 * 2**30:
        raise OSError("Keep at least 7 GiB free after parent staging. Use read-only inputs in a fresh session.")
    print("Verifying CV27 and extracting train, validation and dev audio for C", flush=True)
    clips, report["clips_restored"] = pilot_output_audit.audit_clip_root(
        args.clips, args.archive, args.out, train + validation + panel)
    if rnnt_fbank.available(args.out, cfg["working_bytes"]) < report["policy"]["min_free_bytes"]:
        raise OSError("Insufficient checkpoint reserve after staging audio")
    frontend = SpeedFrontend(clips, cfg["tenths"])
    return clips, frontend, (dev, panel, saved, control)


def fixed_panel(folder, dev, cfg, train, validation):
    panel = rows(verify(folder / "PRIVATE-dev.jsonl", dev["manifest_sha256"]))
    saved = rows(verify(folder / "PRIVATE-dev-predictions.jsonl", cfg["predictions_sha256"]))
    if (len(panel) != dev["data"]["clips"] or len(panel) != len(saved)
            or len({r["source_id"] for r in panel}) != len(panel)
            or any(r["split"] != "validation" or r["source_id"] != s["source_id"]
                   or r["text_normalized"] != s["reference"] for r, s in zip(panel, saved, strict=True))):
        raise ValueError("The fixed dev panel or references changed")
    for key in KEYS:
        if {r[key] for r in panel} & {r[key] for r in train + validation}:
            raise ValueError(f"Unexpected dev overlap by {key}")
    return panel, saved


@torch.no_grad()
def compare(out, report, model, recipe, frontend, sp, panel, deadline):
    dev, clips, saved, control = panel
    history = report["history"]
    if (report["durable_step"] != dev["checkpoints"]["A_final"]["step"]
            or [e["lr"] for e in history[1:]] != [e["lr"] for e in control["history"][1:]]
            or report["train_monitor"]["sample_sha256"] != control["train_monitor"]["sample_sha256"]):
        raise ValueError("Endpoint, learning rates or training monitor changed")
    factors = Counter()
    for entry in history[1:]:
        factors.update(entry["speed_tenths"])
    if sum(factors.values()) != report["full_train_clips"] or not factors["9"] or not factors["11"]:
        raise ValueError("Incomplete speed coverage")
    scores, deltas, private, elapsed = score_panel(
        model, recipe, frontend, sp, dev, clips, saved, deadline, "C", report["durable_step"])
    path = out / "PRIVATE-speed-dev.jsonl"
    write_rows(path, private)
    target = out / "speed-review.json"
    write(target, dict(attempt=out.name, control=dev["attempt"], data=dev["data"],
                       scorer=report["scorer"], speed_tenths=factors, results=scores, comparisons=deltas,
                       validation=history[-1]["validation"], selected_step=report["selected_step"],
                       final_step=report["durable_step"], final_sha256=history[-1]["checkpoint"]["sha256"],
                       training=read(out / "bundle-index.json"), predictions_sha256=sha(path),
                       bootstrap_repeats=dev["policy"]["bootstrap_repeats"], seed=dev["policy"]["seed"],
                       evaluation_seconds=elapsed, limitations=dev["limitations"], test_scored=False))
    print("Share only speed-review.json and rnnt-epoch8.json from", out, flush=True)


@torch.no_grad()
def score_panel(model, recipe, frontend, sp, dev, clips, saved, deadline, arm, current_step):
    print(f"Validating step {current_step} on the clean {len(clips)}-clip panel against saved A and parent", flush=True)
    started = time.monotonic()
    model.eval()
    totals = {name: Counter() for name in ("A_final", "parent", arm)}
    groups = {name: defaultdict(lambda: [0, 0]) for name in ("A_final", "parent")}
    private = []
    for i, (row, old) in enumerate(zip(clips, saved, strict=True), 1):
        ctc.check_time(deadline)
        x, lens = frontend.batch([row])
        encoded, n = model.encoder(x, lens)
        if not 0 < n.item() <= encoded.size(1) or not torch.isfinite(encoded).all().item():
            raise ValueError("Invalid dev encoder result")
        ids = recipe.greedy(model, encoded[:, :n.item()], max_sym_per_frame=1)
        hyp = normalize_text(sp.decode(ids))
        ref = row["text_normalized"]
        private.append(dict(source_id=row["source_id"], reference=ref, hypothesis=hyp, ids=ids))
        errors = {}
        for name, counts in totals.items():
            text = hyp if name == arm else old["hypotheses"][name]
            words = paired_review.edits(ref, text)
            chars = ctc.error_counts(ref, text)
            counts.update(words)
            counts.update(empty_texts=int(not text), character_errors=chars["character_errors"],
                          reference_characters=chars["reference_characters"])
            errors[name] = words["word_errors"]
        for name, speakers in groups.items():
            unit = speakers[row["speaker_hash"]]
            unit[0] += errors[arm] - errors[name]
            unit[1] += len(ref.split())
        if i == 1 or i % 32 == 0 or i == len(clips):
            eta = (time.monotonic() - started) * (len(clips) - i) / i / 60
            print(f"[dev] {100*i/len(clips):.1f}% | step {i}/{len(clips)} | clean dev | ETA {eta:.1f} min", flush=True)
    scores = {}
    for name, counts in totals.items():
        scores[name] = dict(paired_review.summary(counts), cer=counts["character_errors"]/counts["reference_characters"])
        if name != arm and any(scores[name][k] != v for k, v in dev["results"][name].items()):
            raise ValueError(f"Saved {name} scores differ from Notebook 32")
        step = current_step if name == arm else dev["checkpoints"][name]["step"]
        print(f"Step {step} | {name} | WER {scores[name]['wer']:.2%} | CER {scores[name]['cer']:.2%}", flush=True)
    deltas = {arm + "_minus_" + name: dev_review.difference(g, scores, name, dev["policy"], new=arm)
              for name, g in groups.items()}
    return scores, deltas, private, time.monotonic()-started
