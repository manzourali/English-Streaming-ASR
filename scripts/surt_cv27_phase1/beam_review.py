"""One fixed decoder comparison on saved validation features, with optional private WAVs."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys
import time

import torch

import paired_review as paired
from corpus import waveform
from fit import Frontend, load_state, runtime
from phase_common import CFG, FA_PIN, ROOT, head, normalize_text, read, sha, verify, write, write_rows
from recognition import Recipe, persian_tokenizer, strict
from rnnt_fbank import CachedFrontend, frames


def find_cache(override, spec):
    if override:
        return Path(override)
    folder = spec["cache_attempt"] + "/PRIVATE-fbank"
    local = Path("/kaggle/working/surt-cv27-phase1/rnnt-epoch4") / folder
    if local.is_dir():
        return local
    found = list(Path("/kaggle/input").glob(f"**/{folder}/ready.json"))
    if len(found) != 1:
        raise ValueError("Attach Notebook 25 with the complete PRIVATE-fbank folder or set FBANK_DIR.")
    return found[0].parent


def validation_inputs(root, cache, report, spec):
    pins = report["identity"]
    manifest = root / "PRIVATE-parent/freeze/validation.jsonl"
    clips = paired.keyed(verify(manifest, pins["validation_sha256"]))
    greedy = paired.keyed(verify(root / "PRIVATE-val-071844.jsonl", spec["previous_greedy_sha256"]))
    if clips.keys() != greedy.keys() or any(r["split"] != "validation" or not r["speaker_hash"]
                                           for r in clips.values()):
        raise ValueError("Expected the same frozen validation clips")
    print("Verifying cached FP32 features", flush=True)
    metadata = read(verify(cache / "ready.json", report["fbank"]["ready_sha256"]))
    expected = {k: pins[k] for k in ("project_sha", "versions", "archive_sha256", "train_sha256",
                                     "validation_sha256", "frozen_sha256", "tokenizer_sha256")}
    expected.update(format="unpadded-f32le-80-v1", feature_options=Frontend(cache).options)
    if metadata["contract"] != expected or metadata["data_sha256"] != report["fbank"]["data_sha256"]:
        raise ValueError("Fbank contract mismatch")
    verify(cache / "features.f32", metadata["data_sha256"])
    index = read(verify(cache / "index.json", metadata["index_sha256"]))
    frontend = CachedFrontend(cache, index, expected["feature_options"])
    for key, row in clips.items():
        i, n = index[key]
        if (i < 0 or n != frames(row) or i + n > len(frontend.data)
                or row["text_normalized"] != greedy[key]["reference"]):
            raise ValueError("Invalid features or reference")
        x, _ = frontend.batch([row])
        yield key, row["speaker_hash"], row["text_normalized"], x, greedy[key]


def personal_inputs(override, spec):
    folders = [Path(override)] if override else list(
        Path("/kaggle/working/surt-cv27-phase1/paired-reviews").glob("personal.*"))
    matches = [f for f in folders if (f / "personal-paired.json").is_file()
               and sha(f / "personal-paired.json") == spec["personal_report_sha256"]]
    if len(matches) != 1:
        raise ValueError("Set PERSONAL_DIR to the reviewed personal.* folder with the original references")
    folder = matches[0]
    pairs = read(folder / "PRIVATE-input.json")
    saved = read(folder / "PRIVATE-comparison.json")
    if len(pairs) != 5 or len(saved) != 5:
        raise ValueError("Expected the five original WAVs")
    seen = set()
    for (name, ref), old in zip(pairs, saved, strict=True):
        path = verify(Path(name), old["audio_sha256"])
        data, facts = waveform(path)
        if (data is None or facts["waveform_sha256"] in seen or normalize_text(ref) != old["reference"]
                or not old["reference"]):
            raise ValueError("Personal WAV or reference changed")
        seen.add(facts["waveform_sha256"])
        x = Frontend(path.parent).fbank([torch.from_numpy(data)])[0].unsqueeze(0).cuda()
        yield path.name, None, old["reference"], x, dict(hypothesis=old["predictions"]["71844"]["text"])


def bootstrap(groups, spec):
    rng = random.Random(spec["seed"])
    units = [groups[k] for k in sorted(groups)]
    if len(units) != 194:
        raise ValueError("Unexpected validation speaker count")
    draws = []
    n = spec["speaker_resamples"]
    for _ in range(n):
        sample = rng.choices(units, k=len(units))
        draws.append(100 * sum(d for d, _ in sample) / sum(w for _, w in sample))
    draws.sort()
    return dict(seed=spec["seed"], repeats=n, speakers=paired.changes(d for d, _ in units),
                percentile_95_pp=[draws[int(.025*n)-1], draws[int(.975*n)-1]],
                limitation="Exploratory paired speaker interval on reused validation data")


@torch.no_grad()
def compare(items, name, model, recipe, sp, spec, out, baseline, deadline):
    beam = sys.modules[recipe.greedy.__module__].modified_beam_search
    methods = ("greedy", "beam4")
    totals = {m: Counter() for m in methods}
    seconds = Counter()
    groups, diff, private = defaultdict(lambda: [0, 0]), [], []
    total = 256 if name == "validation" else 5
    started = time.monotonic()
    for j, (key, speaker, ref, x, old) in enumerate(items, 1):
        if time.monotonic() > deadline:
            raise TimeoutError("Decoder review exceeded the compute budget")
        encoded, lens = model.encoder(x, torch.tensor([x.shape[1]], device=x.device))
        n = lens.item()
        if not 0 < n <= encoded.shape[1] or not torch.isfinite(encoded).all().item():
            raise ValueError("Invalid encoder output")
        encoded = encoded[:, :n]
        # Both decoders see the same frames. Alternate order and omit the first clip from timing.
        predictions = {}
        for method in (methods if j % 2 else methods[::-1]):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            ids = (recipe.greedy(model, encoded, max_sym_per_frame=spec["greedy_max_sym_per_frame"])
                   if method == "greedy" else beam(model, encoded, lens, beam=spec["beam"])[0])
            torch.cuda.synchronize()
            if j > 1:
                seconds[method] += time.perf_counter() - tick
            text = normalize_text(sp.decode(ids))
            if method == "greedy" and (text != old["hypothesis"] or ("ids" in old and ids != old["ids"])):
                raise ValueError(f"Greedy baseline mismatch on {name} row {j}. Stop before interpreting beam.")
            counts = paired.edits(ref, text)
            totals[method].update(counts)
            totals[method].update(empty_texts=int(not text), tokens=len(ids))
            predictions[method] = dict(text=text, errors=counts["word_errors"], ids=ids)
        change = predictions["beam4"]["errors"] - predictions["greedy"]["errors"]
        diff.append(change)
        if speaker is not None:
            groups[speaker][0] += change
            groups[speaker][1] += len(ref.split())
        private.append(dict(source_id=key, reference=ref, predictions=predictions))
        if j == 1 or j % 8 == 0 or j == total:
            eta = (time.monotonic()-started) * (total-j) / j
            print(f"[{name}] {100*j/total:.1f}% | step {j}/{total} | {name} | ETA {eta/60:.1f} min", flush=True)
    scores = {m: paired.summary(totals[m]) for m in methods}
    if len(diff) != total or any(scores["greedy"][k] != v for k, v in baseline.items()):
        raise ValueError("Greedy aggregate drift")
    write_rows(out / f"PRIVATE-{name}-beam.jsonl", private)
    delta = 100 * sum(diff) / scores["greedy"]["reference_words"]
    result = dict(clips=total, results=scores, greedy_reproduced=True, change=paired.changes(diff),
                  delta_wer_pp=delta, timed_clips=total-1, decoder_only_seconds=dict(seconds))
    if name == "validation":
        result["paired_speaker_bootstrap"] = bootstrap(groups, spec)
    print(f"Status {name} | greedy {scores['greedy']['wer']:.2%} | beam4 {scores['beam4']['wer']:.2%}"
          f" | change {delta:+.2f} pp", flush=True)
    return result


def main():
    out, ice = map(Path, sys.argv[1:3])
    run, features, include, personal = sys.argv[3:]
    start = time.monotonic()
    spec = read(out / "beam_review.json")
    root = paired.locate(run)
    report = read(verify(root / "rnnt-epoch7.json", spec["report_sha256"]))
    verify(out / "paired_review.py", spec["paired_review_sha256"])
    verify(out / "rnnt_fbank.py", report["identity"]["source_hashes"]["rnnt_fbank.py"])
    env = runtime()
    pins, entry = report["identity"], report["history"][-1]
    if (head(ROOT) != spec["project_sha"] or pins["project_sha"] != spec["project_sha"]
            or env["versions"] != pins["versions"] or env["precision"] != pins["precision"]
            or pins["icefall_sha"] != spec["icefall_sha"] or CFG["icefall_revision"] != pins["icefall_sha"]
            or pins["tokenizer_sha256"] != FA_PIN["sha256"] or report["test_scored"]
            or entry["step"] != spec["step"] or report["selected_step"] != spec["step"]):
        raise ValueError("Reviewed training run or runtime mismatch")
    sp, _ = persian_tokenizer()
    recipe = Recipe(ice)
    digest = report["recognizer_export"]["sha256"]
    state = load_state(verify(root / "PRIVATE-persian-recognizer.pt", digest))
    if (state["training_checkpoint_sha256"] != entry["checkpoint"]["sha256"]
            or state["tokenizer_sha256"] != FA_PIN["sha256"] or state["model_args"] != CFG["base_args"]
            or state["icefall_revision"] != CFG["icefall_revision"]):
        raise ValueError("Unexpected exported recognizer")
    model = recipe.single()
    strict(model, state["model"])
    del state
    for module in model.modules():
        if hasattr(module, "batch_count"):
            module.batch_count = spec["step"]
    for module in model.encoder.modules():
        if hasattr(module, "batch_count"):
            module.batch_count = report["policy"]["encoder_start"] + spec["step"] - report["policy"]["encoder_step_origin"]
    model.cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    deadline = start + spec["deadline_seconds"]
    inputs = validation_inputs(root, find_cache(features, spec), report, spec)
    baseline = {k: entry["validation"][k] for k in ("word_errors", "reference_words", "exact_matches")}
    info = dict(policy=spec, environment=env, export_sha256=digest, test_scored=False, optimizer_updates=0,
                scorer=report["scorer"], source_sha256={f.name: sha(f) for f in out.glob("*.py")},
                feature_sha256=report["fbank"]["data_sha256"], attempt=out.name)
    result = compare(inputs, "validation", model, recipe, sp, spec, out, baseline, deadline)
    write(out / "validation-beam.json", dict(**info, **result, elapsed_seconds=time.monotonic()-start,
                                            peak_gpu_bytes=torch.cuda.max_memory_allocated()))
    print("Share only the aggregate report", out / "validation-beam.json", flush=True)
    if include == "1":
        started = time.monotonic()
        result = compare(personal_inputs(personal, spec), "personal", model, recipe, sp, spec, out,
                         dict(word_errors=70, reference_words=115, exact_matches=0), deadline)
        write(out / "personal-beam.json", dict(**info, **result, elapsed_seconds=time.monotonic()-started))
        print("Share only the aggregate report", out / "personal-beam.json", flush=True)


if __name__ == "__main__":
    main()
