"""CV27 acoustic control. Inspect the old greedy path, then train only Base encoder + fresh CTC."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tarfile
import time
import traceback

from lhotse import CutSet
from lhotse.cut import MonoCut
from lhotse.dataset import SimpleCutSampler
from lhotse.utils import fix_random_seed
import torch
from torch import nn
from torch.nn import functional as F

import pilot_output_audit as pilot
from corpus import KEYS, frozen_receipt
from fit import FIT, Frontend, load_frozen, load_state, losses, runtime
from phase_common import (BASE, CFG, FA, FA_PIN, ROOT, atomic, head, normalize_text, read,
                          rows, sha, verify, write, write_rows)
from recognition import Recipe, STREAM, import_file, persian_tokenizer, strict
from streaming_asr.metrics.asr import _edit_distance


REPORT = "ctc-control.json"
WARM_MEMBER = "runs/cv27-p1-first-epoch-01/audit/warm-start.pt"


def inputs(args, policy, sp):
    parent = args.pilot
    if parent.is_file() or (parent / "PRIVATE-recovery.tar.gz").is_file():
        bundle = parent if parent.is_file() else parent / "PRIVATE-recovery.tar.gz"
        parent = pilot.extract_inputs(bundle, args.out / "PRIVATE-inputs")
    frozen = parent / "freeze" if (parent / "freeze/frozen.json").is_file() else args.frozen
    report = read(verify(parent / pilot.REPORT, policy["pilot_report_sha256"]))
    pins = report["identity"]
    if (report["status"] != "complete" or report["optimizer_steps"] != 4412
            or head(ROOT) != pins["project_sha"] or CFG["icefall_revision"] != pins["icefall_sha"]
            or CFG["seed"] != pins["seed"] or pins["tokenizer_sha256"] != FA_PIN["sha256"]
            or report["optimizer"] != dict(base_lr=policy["base_lr"], clipping_scale=policy["clipping_scale"])
            or report["reference_eden"] != policy["eden"]):
        raise ValueError("Reference pilot identity or optimizer mismatch")
    return parent, frozen, report, *load_splits(parent, frozen, pins, policy, sp)


def load_splits(parent, frozen, pins, policy, sp):
    verify(frozen / "frozen.json", pins["frozen_sha256"])
    receipt = frozen_receipt(frozen)
    verify(frozen / "validation.jsonl", pins["validation_sha256"])
    validation = load_frozen(frozen, "validation")
    train = rows(verify(parent / pilot.TRAIN_MANIFEST, pins["train_subset_sha256"]))
    for split, records in (("train", train), ("validation", validation)):
        if len(records) != policy[split + "_clips"] or len({r["source_id"] for r in records}) != len(records):
            raise ValueError(f"Incorrect or duplicate {split} records")
        for r in records:
            ids = r["labels"]
            if (r["split"] != split or r["exclusion"] or not ids or not r["text_normalized"]
                    or any(not 2 <= i < 500 for i in ids) or ids != sp.encode(r["text_normalized"], out_type=int)
                    or ids.count(2) != r["unknown"]):
                raise ValueError(f"Invalid {split} membership, normalization or BPE")
    for key in KEYS:
        if {r[key] for r in train} & {r[key] for r in validation}:
            raise ValueError(f"Train and validation overlap by {key}")
    seen = sorted(train, key=lambda r: (
        hashlib.sha256(f'{CFG["seed"]}:pilot-output-audit:{r["source_id"]}'.encode()).digest(), r["source_id"]
    ))[:policy["seen_clips"]]
    if hashlib.sha256("\n".join(r["source_id"] for r in seen).encode()).hexdigest() != policy["seen_sample_sha256"]:
        raise ValueError("Seen-train sample differs from the previous audit")
    return receipt, train, seen, validation


def initial_encoder(path, expected, out):
    # The first-epoch recovery was packed relative to PHASE_HOME. Read only the pinned warm start.
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                if member.name == WARM_MEMBER:
                    if not member.isfile() or not 0 < member.size <= 256 * 1024**2:
                        raise ValueError("Invalid warm-start archive member")
                    path = out / "PRIVATE-warm-start.pt"
                    with archive.extractfile(member) as stream:
                        atomic(path, lambda dest: shutil.copyfileobj(stream, dest))
                    break
            else:
                raise ValueError("Expected the first-epoch recovery containing " + WARM_MEMBER)
    digest = sha(path)
    if digest == expected:
        state = load_state(path)["model"]
        source = "audited_warm_start"
    elif digest == BASE["assets"]["exp/surt_base/pretrained.pt"]:
        # This exact official file is the source of every encoder tensor in the warm start.
        state = torch.load(path, map_location="cpu", weights_only=False)["model"]
        source = "pinned_official_base_encoder"
    else:
        raise ValueError("Encoder input SHA mismatch. Use the original warm-start.pt or official Base.")
    return {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}, source, digest


class AcousticControl(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        native = recipe.full()
        self.encoder = native.encoder
        self.ctc_output = native.ctc_output
        if (not isinstance(self.ctc_output[0], nn.Dropout) or self.ctc_output[0].p != 0.1
                or self.ctc_output[1].weight.shape != (500, 256)
                or not isinstance(self.ctc_output[2], nn.LogSoftmax)):
            raise ValueError("Unexpected Base CTC head contract")

    def forward(self, x, lengths):
        hidden, frames = self.encoder(x, lengths)
        expected = ((lengths - 7) // 2 + 1) // 2
        if (not torch.equal(frames, expected) or frames.min().item() <= 0
                or frames.max().item() > hidden.size(1)):
            raise ValueError("Invalid encoder lengths")
        log_probs = self.ctc_output(hidden)
        if not torch.isfinite(log_probs).all().item():
            raise FloatingPointError("Nonfinite CTC log probabilities")
        return log_probs, frames


def set_step(model, step):
    for module in model.modules():
        if hasattr(module, "batch_count"):
            module.batch_count = step


def required_frames(row):
    ids = row["labels"]
    return len(ids) + sum(a == b for a, b in itertools.pairwise(ids))


def ctc_losses(log_probs, frames, records):
    lengths = frames.detach().cpu().long()
    if any(n < required_frames(r) for n, r in zip(lengths.tolist(), records, strict=True)):
        raise ValueError("CTC cannot align the target including adjacent repeats. No records were dropped.")
    target_lengths = torch.tensor([len(r["labels"]) for r in records], dtype=torch.long)
    labels = torch.tensor([i for r in records for i in r["labels"]], dtype=torch.long, device=log_probs.device)
    values = F.ctc_loss(log_probs.transpose(0, 1).contiguous(), labels, lengths, target_lengths,
                        blank=0, reduction="none", zero_infinity=False)
    if not torch.isfinite(values).all().item():
        raise FloatingPointError("Nonfinite CTC loss")
    return values


def pairs(records):
    # Adjacent durations, both directions, within one split. No permutations during updates.
    ordered = sorted(records, key=lambda r: (r["duration_seconds"], r["source_id"]))
    return zip(ordered[::2], ordered[1::2], strict=True)


def summarize_pairs(deltas):
    return dict(pairs=len(deltas), correct_lower=sum(d > 1e-5 for d in deltas),
                swapped_lower=sum(d < -1e-5 for d in deltas), tied=sum(abs(d) <= 1e-5 for d in deltas),
                mean_swapped_minus_correct_per_pair=sum(deltas) / len(deltas) if deltas else None)


def check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Compute budget exhausted")


@torch.inference_mode()
def inspect_rnnt(recipe, parent, report, frontend, validation, deadline):
    """Count actual joiner decisions on the previously collapsed checkpoint."""
    state = load_state(verify(parent / pilot.CHECKPOINT, pilot.CHECKPOINT_SHA256), report["identity"])
    model = recipe.single()
    strict(model, state["model"])
    set_step(model, 4412)
    model.cuda().eval()
    decisions, positions, outputs, quarters = Counter(), Counter(), Counter(), Counter()
    deltas, scores = [], []
    features, encodings = set(), set()
    for pair in pairs(validation):
        differences = []
        for r, other in (pair, pair[::-1]):
            check_time(deadline)
            x, lengths = frontend.batch([r])
            encoded, lens = model.encoder(x, lengths)
            n = lens.item()
            encoded = encoded[:, :n]
            if n <= 0 or not torch.isfinite(encoded).all().item():
                raise FloatingPointError("Invalid pilot encoder output")
            features.add(hashlib.sha256(x.cpu().numpy().tobytes()).digest())
            encodings.add(hashlib.sha256(encoded.cpu().numpy().tobytes()).digest())
            scores.clear()
            hook = model.joiner.register_forward_hook(lambda m, args, y: scores.append(y.detach().reshape(-1)))
            try:
                trace = recipe.greedy(model, encoded, max_sym_per_frame=1, return_timestamps=True)
            finally:
                hook.remove()
            # Pinned greedy_search returns DecodingResults([hyp], [timestamp]) even for B=1.
            if len(trace.hyps) != 1 or len(trace.timestamps) != 1:
                raise ValueError("Expected one utterance in the timestamped Icefall greedy result")
            tokens, timestamps = trace.hyps[0], trace.timestamps[0]
            if len(scores) != n:
                raise ValueError(f"Greedy visited {len(scores)} joiner frames for {n} encoder frames")
            winners = torch.stack(scores).argmax(-1).tolist()
            emitted = [t for t, i in enumerate(winners) if i not in (0, 2)]
            if emitted != timestamps:
                raise ValueError(f"Greedy timestamps differ from joiner emissions "
                                 f"(greedy={len(timestamps)}, joiner={len(emitted)}, frames={n})")
            if [winners[t] for t in emitted] != tokens:
                raise ValueError(f"Greedy token IDs differ from joiner argmax "
                                 f"(greedy={len(tokens)}, joiner={len(emitted)}, frames={n})")
            decisions.update(frames=n, blanks=winners.count(0), unknowns=winners.count(2),
                             emitted=len(emitted), after_first=n - emitted[0] - 1 if emitted else 0,
                             blanks_after_first=winners[emitted[0]+1:].count(0) if emitted else 0)
            outputs[tuple(tokens)] += 1
            if len(emitted) == 1:
                quarters[1 + 4 * emitted[0] // n] += 1
                positions["first_frame" if emitted[0] == 0 else
                          "last_frame" if emitted[0] == n - 1 else "interior"] += 1
            if r["labels"] != other["labels"] and n >= required_frames(other):
                _, correct = losses(model, x, lengths, [r])
                _, swapped = losses(model, x, lengths, [other])
                differences.append(swapped["pruned"] - correct["pruned"])
        if len(differences) == 2:
            deltas.append(sum(differences))
    return dict(step=4412, utterances=len(validation), distinct_feature_tensors=len(features),
                distinct_encoder_tensors=len(encodings), distinct_token_sequences=len(outputs),
                one_token_utterances=sum(v for k, v in outputs.items() if len(k) == 1),
                decisions=dict(decisions), single_token_positions=dict(positions),
                single_token_quarters=dict(quarters), matches_constant_single_token_audit=(
                    len(outputs) == 1 and len(next(iter(outputs))) == 1),
                pruned_rnnt_reference_pairs=summarize_pairs(deltas))


def error_counts(ref, hyp):
    a, b = ref.split(), hyp.split()
    c, d = list("".join(a)), list("".join(b))
    return dict(word_errors=_edit_distance(a, b), reference_words=len(a),
                character_errors=_edit_distance(c, d), reference_characters=len(c))


@torch.inference_mode()
def measure(model, frontend, records, sp, deadline, private_path):
    model.eval()
    totals, hypotheses, lengths = Counter(), Counter(), Counter()
    correct_loss, deltas, private = 0.0, [], []
    matched_errors, swapped_errors = 0, 0
    for pair in pairs(records):
        differences = []
        for r, other in (pair, pair[::-1]):
            check_time(deadline)
            logp, frames = model(*frontend.batch([r]))
            n = frames.item()
            value = ctc_losses(logp, frames, [r]).item()
            correct_loss += value
            if r["labels"] != other["labels"] and n >= required_frames(other):
                differences.append(ctc_losses(logp, frames, [other]).item() - value)
            path = logp[0, :n].argmax(dim=-1).tolist()
            # CTC first merges adjacent repeats. An intervening blank preserves the repeated label.
            ids = [i for i, _ in itertools.groupby(path) if i != 0]
            ref, hyp = r["text_normalized"], normalize_text(sp.decode(ids))
            counts = error_counts(ref, hyp)
            totals.update(counts)
            matched_errors += counts["character_errors"]
            swapped_errors += error_counts(other["text_normalized"], hyp)["character_errors"]
            totals.update(exact_matches=int(ref == hyp), empty_normalized_texts=int(not hyp),
                          empty_token_sequences=int(not ids), emitted_tokens=len(ids), reference_tokens=len(r["labels"]),
                          blank_frames=path.count(0), encoder_frames=n, unknown_emissions=ids.count(2),
                          sos_eos_emissions=ids.count(1), multi_token_utterances=int(len(ids) > 1))
            hypotheses[hyp] += 1
            lengths[len(ids)] += 1
            private.append(dict(source_id=r["source_id"], reference=ref, hypothesis=hyp, ids=ids))
        if len(differences) == 2:
            deltas.append(sum(differences))
    write_rows(private_path, private)
    return dict(**totals, utterances=len(records), wer=totals["word_errors"] / totals["reference_words"],
                cer=totals["character_errors"] / totals["reference_characters"],
                mean_ctc_loss_per_clip=correct_loss / len(records), emitted_length_histogram=dict(sorted(lengths.items())),
                distinct_normalized_outputs=len(hypotheses), most_common_output_count=hypotheses.most_common(1)[0][1],
                ctc_reference_pairs=summarize_pairs(deltas),
                greedy_swapped_character_errors=swapped_errors,
                greedy_character_error_advantage=swapped_errors - matched_errors)


def sampler_for(train, policy):
    cuts = CutSet.from_cuts(MonoCut(id=r["source_id"], start=0.0, duration=r["duration_seconds"], channel=0)
                            for r in train)
    return SimpleCutSampler(cuts, max_duration=policy["max_batch_seconds"], shuffle=True,
                            drop_last=False, seed=policy["seed"])


def train_pass(model, optimizer, scheduler, sampler, lookup, epoch, frontend, report, deadline, reference,
               *, interval=None):
    policy = report["policy"]
    scheduler.step_epoch(epoch)
    if interval is None:
        sampler.set_epoch(epoch)
        fix_random_seed(policy["seed"] + epoch)
    else:
        # A slice of one precomputed full-epoch sampler. Validation and checkpoint
        # serialization must not change the RNG stream for the next slice.
        fix_random_seed(interval["seed"])
    model.train()
    used, batch_hash = Counter(), hashlib.sha256()
    loss_sum = peak_norm = 0.0
    count = 0
    for batch in sampler:
        check_time(deadline)
        ids = [cut.id for cut in batch]
        records = [lookup[i] for i in ids]
        if not ids or sum(r["duration_seconds"] for r in records) > policy["max_batch_seconds"] + 1e-6:
            raise ValueError("Invalid batch duration")
        optimizer.zero_grad()
        logp, frames = model(*frontend.batch(records))
        loss = ctc_losses(logp, frames, records).sum()
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite batch loss")
        loss.backward()
        norms = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
        norm = torch.stack(norms).norm().item() if norms else 0.0
        if not math.isfinite(norm) or norm <= 0:
            raise FloatingPointError("Nonfinite or zero gradient")
        step = report["optimizer_steps"] + 1
        proof = {}
        if step == report.get("resumed_step", 0) + 1:
            for name in ("encoder", "ctc_output"):
                module = getattr(model, name)
                candidate = next(((k, p) for k, p in module.named_parameters()
                                  if p.grad is not None and torch.count_nonzero(p.grad).item()), None)
                if candidate is None:
                    raise FloatingPointError(f"No nonzero gradient for {name}")
                key, param = candidate
                proof[f"{name}.{key}"] = (param, param.detach().clone())
        set_step(model, step)
        scheduler.step_batch(step)
        optimizer.step()
        report["optimizer_steps"] = step
        if proof:
            changes = {k: (p.detach() - before).abs().max().item() for k, (p, before) in proof.items()}
            if not all(math.isfinite(x) and x > 0 for x in changes.values()):
                raise FloatingPointError("Expected finite encoder and CTC head updates")
            key = "first_resumed_update" if "resumed_step" in report else "first_update"
            report[key] = dict(step=step, gradient_norm=norm, max_absolute_change=changes,
                               lr=optimizer.param_groups[0]["lr"], loss=loss.item())
        used.update(ids)
        count += len(ids)
        batch_hash.update((",".join(ids) + "\n").encode())
        peak_norm = max(norm, peak_norm)
        loss_sum += loss.item()
        if step % policy["progress_updates"] == 0 or count == len(lookup):
            if interval is None:
                done = (epoch * len(lookup) + count) / (policy["passes"] * len(lookup))
                position = f"pass {epoch+1}/{policy['passes']} | {count}/{len(lookup)}"
            else:
                processed = interval["offset"] + count
                done = processed / policy["train_clips"]
                position = f"full train | {processed}/{policy['train_clips']}"
            filled = int(24 * done)
            print(f"[{'#' * filled}{'.' * (24 - filled)}] {done:.1%} | {position}"
                  f" | step {step} | mean CTC {loss_sum/count:.3f}", flush=True)
    if (used != Counter(lookup.keys()) or report["optimizer_steps"] != reference["step"]
            or batch_hash.hexdigest() != reference["batch_order_sha256"]):
        raise ValueError("Coverage or batch order differs from the expected plan")
    if {v["step"] for v in optimizer.state.values()} != {report["optimizer_steps"]}:
        raise ValueError("ScaledAdam step mismatch")
    return dict(train_clips=count, train_ctc_loss_per_clip=loss_sum / count, peak_gradient_norm=peak_norm,
                batch_order_sha256=batch_hash.hexdigest(), lr=optimizer.param_groups[0]["lr"])


def checkpoint(out, recipe, model, optimizer, scheduler, entry, identity):
    step = entry["step"]
    path = out / f"PRIVATE-ctc-{step:06}.pt"
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    state = dict(model=weights, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 step=step, completed_passes=entry["passes"], identity=identity, validation=entry["validation"],
                 python_rng=random.getstate(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    atomic(path, lambda stream: torch.save(state, stream))
    saved = load_state(path, identity)
    strict(AcousticControl(recipe), saved["model"])
    if any(not torch.equal(v, saved["model"][k]) for k, v in weights.items()):
        raise ValueError("CTC checkpoint reload differs from in-memory parameters")
    return dict(file=path.name, sha256=sha(path), strict_model_reload=True)


def checkpoint_path(folder, entry):
    name = f"PRIVATE-ctc-{entry['step']:06}.pt"
    if name != entry["checkpoint"]["file"]:
        raise ValueError("Wrong checkpoint filename")
    return verify(folder / name, entry["checkpoint"]["sha256"])


def prior_report(folder):
    for name in (REPORT, "ctc-zipformer.json", "ctc-continue.json"):
        if (folder / name).is_file():
            return read(folder / name)
    receipts = sorted(folder.glob("progress-[0-9][0-9].json"))
    if not receipts:
        raise ValueError("No completed CTC pass found in RESUME_DIR")
    return read(receipts[-1])


def resume(folder, report, model, optimizer, scheduler, *, parent_identity=None):
    previous = prior_report(folder)
    history = previous["history"]
    expected = parent_identity if parent_identity is not None else report["identity"]
    if (previous["identity"] != expected or len(history) < 2
            or len(history) > report["policy"]["passes"]):
        raise ValueError("Resume requires an incomplete matching CTC run with a completed pass")
    step = restore_training_state(folder, history[-1], expected, model, optimizer, scheduler,
                                  passes=len(history) - 1, eden_epoch=len(history) - 2)
    # Every pass explicitly re-seeds the sampler, Python, NumPy and Torch.
    report.update(history=history, optimizer_steps=step, resumed_step=step,
                  first_update=previous["first_update"], rnnt_trace=previous["rnnt_trace"])


def restore_training_state(folder, last, expected, model, optimizer, scheduler, *, passes, eden_epoch):
    state = load_state(checkpoint_path(folder, last), expected)
    step = last["step"]
    # JSON object keys in the output-length histogram are strings on disk.
    saved_validation = json.loads(json.dumps(state["validation"], allow_nan=False))
    if (state["step"] != step or state["completed_passes"] != passes
            or saved_validation != last["validation"]):
        raise ValueError("Inconsistent completed-pass checkpoint")
    strict(model, state["model"])
    set_step(model, step)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if ({v["step"] for v in optimizer.state.values()} != {step}
            or (scheduler.batch, scheduler.epoch) != (step, eden_epoch)):
        raise ValueError("Optimizer or scheduler cursor mismatch")
    return step


def rank(entry):
    v = entry["validation"]
    return v["word_errors"], v["character_errors"], v["empty_normalized_texts"], entry["step"]


def export_encoder(out, model, recipe, best, checkpoint_file, selected_identity, identity):
    state = load_state(checkpoint_file, selected_identity)
    strict(model, state["model"])
    encoder = {k: v for k, v in state["model"].items() if k.startswith("encoder.")}
    path = out / "PRIVATE-encoder.pt"
    export = dict(model=encoder, scope="ctc_diagnostic_encoder_only", identity=identity,
                  source_checkpoint_sha256=best["checkpoint"]["sha256"], step=best["step"])
    atomic(path, lambda stream: torch.save(export, stream))
    loaded = load_state(path, identity)["model"]
    target = recipe.single()
    strict(target.encoder, {k.removeprefix("encoder."): v for k, v in loaded.items()})
    return dict(file=path.name, sha256=sha(path), strict_single_encoder_reload=True,
                tensors=len(encoder), scope=export["scope"])


def finish(args, model, recipe, report, parent, frozen):
    out = args.out
    trained = report["history"][1:]
    report_name = REPORT
    files = {"run.json": out / "run.json", "source/ctc_control.py": Path(__file__),
             "source/ctc_control.json": args.policy, "source/pilot_output_audit.py": Path(pilot.__file__),
             pilot.TRAIN_MANIFEST: parent / pilot.TRAIN_MANIFEST, "freeze/frozen.json": frozen / "frozen.json",
             "freeze/validation.jsonl": frozen / "validation.jsonl", "tokenizer/bpe.model": FA / "bpe.model",
             "tokenizer/tokens.txt": FA / "tokens.txt"}
    if args.zipformer_policy:
        import ctc_zipformer
        report_name = ctc_zipformer.REPORT
        files["source/ctc_zipformer.py"] = Path(ctc_zipformer.__file__)
        files["source/ctc_zipformer.json"] = args.zipformer_policy
        if (out / "zipformer-import.json").is_file():
            files["zipformer-import.json"] = out / "zipformer-import.json"
    if args.continue_policy:
        import ctc_continue
        report_name = ctc_continue.REPORT
        files["source/ctc_continue.py"] = Path(ctc_continue.__file__)
        files["source/ctc_continue.json"] = args.continue_policy
        files["parent/ctc-control.json"] = parent / REPORT
        baseline_step = report["continuation"]["start_step"]
        if not any(e["step"] > baseline_step for e in trained):
            trained = []
    files[report_name] = out / report_name
    if trained:
        best = min(trained, key=rank)
        validation = best["validation"]
        report["validation_comparisons"] = {}
        for label, baseline in (("initial_ctc", report["history"][0]["validation"]),
                                ("pilot_rnnt", report["pilot_validation"])):
            if any(validation[k] != baseline[k] for k in ("reference_words", "reference_characters")):
                raise ValueError("Mismatched validation denominator")
            report["validation_comparisons"][label] = {
                k + "_reduction": baseline[k] - validation[k] for k in ("word_errors", "character_errors")
            }
        if args.zipformer_policy:
            ctc_zipformer.add_comparison(report, best)
        if args.continue_policy:
            baseline = next(e["validation"] for e in trained if e["step"] == baseline_step)
            report["validation_comparisons"]["prior_ctc_selected"] = {
                k + "_reduction": baseline[k] - validation[k] for k in ("word_errors", "character_errors")
            }
        for entry in (best, trained[-1]):
            name = entry["checkpoint"]["file"]
            folder = out if (out / name).is_file() else args.resume_dir
            if args.continue_policy and entry["step"] == baseline_step:
                folder = parent
            files[name] = checkpoint_path(folder, entry)
        selected = best["checkpoint"]
        selected_identity = report["identity"]
        if args.continue_policy and best["step"] == baseline_step:
            selected_identity = read(parent / REPORT)["identity"]
        export = export_encoder(out, model, recipe, best, files[selected["file"]],
                                selected_identity, report["identity"])
        files[export["file"]] = out / export["file"]
        report.update(selected_step=best["step"], durable_step=trained[-1]["step"],
                      encoder_export=export)
    write(out / report_name, report)
    print(f"Share only the aggregate report: {out / report_name}", flush=True)
    if trained:
        def save(stream):
            with tarfile.open(fileobj=stream, mode="w:gz", compresslevel=1) as archive:
                for name, path in files.items():
                    archive.add(path, arcname=name, recursive=False)
        recovery = out / "PRIVATE-ctc-recovery.tar.gz"
        atomic(recovery, save)
        write(out / "bundle-index.json", dict(report_sha256=sha(out / report_name), recovery_sha256=sha(recovery)))
        print(f"Private recovery: {recovery}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "pilot", "frozen", "icefall", "clips", "archive", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--start", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--zipformer-policy", type=Path)
    mode.add_argument("--continue-policy", type=Path)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized or not Path("/kaggle/input").is_dir():
        parser.error("This control is restricted to the authorized Kaggle cell")
    start = time.monotonic()
    policy = read(args.policy)
    verify(Path(pilot.__file__), policy["helper_sha256"])
    if (head(ROOT) != policy["training_project_sha"] or CFG["icefall_revision"] != policy["icefall_sha"]
            or CFG["seed"] != policy["seed"] or FIT["decode_max_symbols_per_frame"] != 1):
        raise ValueError("Wrong pinned settings")
    env = runtime()
    recipe = Recipe(args.icefall)
    sp, _ = persian_tokenizer()
    if args.continue_policy:
        import ctc_continue
        continuation, parent, previous = ctc_continue.restore_inputs(args, policy, env)
        frozen = parent / "freeze"
        receipt, train, seen, validation = load_splits(parent, frozen, previous["identity"], policy, sp)
        policy = dict(policy, passes=continuation["target_passes"])
    else:
        parent, frozen, previous, receipt, train, seen, validation = inputs(args, policy, sp)
    pins = previous["identity"]
    upstream = import_file("ctc_scaled_adam", verify(args.icefall / STREAM / "optim.py",
                                                     policy["upstream_optimizer_sha256"]))
    if args.zipformer_policy:
        import ctc_zipformer
        spec = ctc_zipformer.policy_for(args, pins)
        source, digest = ctc_zipformer.SOURCE, spec["sha256"]
        if args.resume_dir:
            import_receipt = prior_report(args.resume_dir)["encoder_import"]
        else:
            initial, import_receipt = ctc_zipformer.load_encoder(args, recipe, spec)
    elif args.continue_policy:
        source, digest = pins["encoder_source"], pins["encoder_input_sha256"]
    elif not args.resume_dir:
        if not args.start:
            raise ValueError("Mount the first epoch warm-start.pt or provide START_INPUT")
        initial, source, digest = initial_encoder(args.start, pins["warm_start_sha256"], args.out)
    else:
        saved = prior_report(args.resume_dir)["identity"]
        source, digest = saved["encoder_source"], saved["encoder_input_sha256"]
        if digest not in (pins["warm_start_sha256"], BASE["assets"]["exp/surt_base/pretrained.pt"]):
            raise ValueError("Unrecognized encoder source")
    if shutil.disk_usage(args.out).free < policy["min_free_bytes"]:
        raise OSError("Working disk is below the checkpoint reserve")
    clips, restored = pilot.audit_clip_root(args.clips, args.archive, args.out, train + validation)
    frontend = Frontend(clips)
    identity = dict(project_sha=head(ROOT), icefall_sha=CFG["icefall_revision"], source_sha256=sha(Path(__file__)),
                    policy_sha256=sha(args.policy), seed=CFG["seed"], precision=env["precision"], versions=env["versions"],
                    encoder_source=source, encoder_input_sha256=digest, tokenizer_sha256=FA_PIN["sha256"],
                    pilot_report_sha256=policy["pilot_report_sha256"], pilot_checkpoint_sha256=pilot.CHECKPOINT_SHA256,
                    frozen_sha256=pins["frozen_sha256"], train_subset_sha256=pins["train_subset_sha256"],
                    validation_sha256=pins["validation_sha256"], seen_sample_sha256=policy["seen_sample_sha256"])
    if args.zipformer_policy:
        identity.update(zipformer_policy_sha256=sha(args.zipformer_policy),
                        zipformer_loader_sha256=sha(Path(ctc_zipformer.__file__)))
    if args.continue_policy:
        identity.update(continue_policy_sha256=sha(args.continue_policy),
                        continuation_source_sha256=sha(Path(ctc_continue.__file__)),
                        parent_checkpoint_sha256=continuation["checkpoint_sha256"])
    write(args.out / "run.json", dict(identity=identity, environment=env, command=sys.argv,
                                     feature_options=frontend.options, clip_root=str(clips)))
    report = dict(scope="cv27_ctc_acoustic_control", attempt=args.out.name, identity=identity, policy=policy,
                  environment=env, data=previous["data"], quality_gate=receipt["quality_gate"], test_scored=False,
                  pilot_validation=previous["history"][-1]["validation"],
                  scorer="CTC greedy, Persian normalization, word tokens and non-whitespace characters",
                  pairing="Adjacent recordings by duration within split. Positive delta favors real pairing.",
                  clips_restored=restored, history=[], optimizer_steps=0, status="running")
    if args.zipformer_policy:
        report.update(scope="cv27_ctc_librispeech_encoder_comparison", zipformer_policy=spec,
                      encoder_import=import_receipt, rnnt_trace=None)
    if args.continue_policy:
        report.update(scope="cv27_ctc_surt_continuation", continuation=continuation,
                      pilot_validation=previous["pilot_validation"])
    fix_random_seed(policy["seed"])
    model = AcousticControl(recipe)
    if not args.resume_dir and not args.continue_policy:
        strict(model.encoder, initial)
        del initial
    model.cuda()
    optimizer = upstream.ScaledAdam(model.parameters(), lr=policy["base_lr"], clipping_scale=policy["clipping_scale"],
                                    parameters_names=[[name for name, _ in model.named_parameters()]])
    scheduler = upstream.Eden(optimizer, **policy["eden"])
    lookup = {r["source_id"]: r for r in train}
    sampler = sampler_for(train, policy)
    compute = time.monotonic()
    deadline = compute + policy["session_seconds"]
    torch.cuda.reset_peak_memory_stats()

    def evaluate(epoch, **metrics):
        step = report["optimizer_steps"]
        entry = dict(passes=epoch, step=step, **metrics)
        for split, records in (("seen_train", seen), ("validation", validation)):
            private = args.out / f"PRIVATE-{split}-pass-{epoch:02}.jsonl"
            v = measure(model, frontend, records, sp, deadline, private)
            entry[split] = v
            p = v["ctc_reference_pairs"]
            print(f"CTC pass {epoch} | {split} | WER {v['wer']:.2%} | CER {v['cer']:.2%}"
                  f" | empty {v['empty_normalized_texts']}/{len(records)} | distinct {v['distinct_normalized_outputs']}"
                  f" | paired wins {p['correct_lower']}/{p['pairs']}", flush=True)
        if epoch:
            if shutil.disk_usage(args.out).free < policy["min_free_bytes"]:
                raise OSError("Working disk is below the checkpoint reserve")
            entry["checkpoint"] = checkpoint(args.out, recipe, model, optimizer, scheduler, entry, identity)
        write(args.out / f"pass-{epoch:02}.json", entry)
        report["history"].append(entry)
        if epoch:
            write(args.out / f"progress-{epoch:02}.json", report)

    try:
        if args.continue_policy:
            resume(args.resume_dir or parent, report, model, optimizer, scheduler,
                   parent_identity=None if args.resume_dir else pins)
            ctc_continue.verify_resume(report, model, optimizer, scheduler, measure, frontend, validation,
                                       sp, deadline, args.out)
        elif args.resume_dir:
            resume(args.resume_dir, report, model, optimizer, scheduler)
            print(f"Resumed CTC from step {report['optimizer_steps']}", flush=True)
        else:
            if not args.zipformer_policy:
                print("Tracing the saved RNN-T on validation before training the independent CTC model", flush=True)
                trace = inspect_rnnt(recipe, parent, previous, frontend, validation, deadline)
                write(args.out / "rnnt-trace.json", trace)
                report["rnnt_trace"] = trace
                print(f"RNN-T | {trace['distinct_token_sequences']} distinct outputs"
                      f" | emission positions {trace['single_token_positions']} | {trace['decisions']}", flush=True)
            scheduler.step_epoch(0)
            evaluate(0)
        for epoch in range(len(report["history"]) - 1, policy["passes"]):
            if args.continue_policy:
                plan = ctc_continue.schedule(sampler_for(train, policy), policy, epoch, report["optimizer_steps"])
            else:
                plan = previous["history"][epoch + 1]
            metrics = train_pass(model, optimizer, scheduler, sampler, lookup, epoch, frontend, report,
                                 deadline, plan)
            evaluate(epoch + 1, **metrics)
        report["status"] = "complete"
    except (TimeoutError, FloatingPointError, ValueError, RuntimeError, OSError) as exc:
        traceback.print_exc()
        report.update(status="incomplete", failure_type=type(exc).__name__)
        print(f"Stopped after {report['optimizer_steps']} updates | {type(exc).__name__} | {exc}", flush=True)
    report.update(elapsed_seconds=time.monotonic() - start, compute_seconds=time.monotonic() - compute,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    finish(args, model, recipe, report, parent, frozen)
    if report["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
