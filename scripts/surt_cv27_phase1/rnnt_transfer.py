"""Frozen Persian CTC encoder, fresh single-talker Icefall transducer, fixed validation."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import shutil
import sys
import tarfile
import time
import traceback

import k2
from lhotse.utils import fix_random_seed
import torch
from torch.nn.utils.rnn import pad_sequence

import ctc_control as ctc
import pilot_output_audit as pilot
from fit import FIT, Frontend, load_state, losses, runtime
from phase_common import CFG, FA, FA_PIN, ROOT, atomic, head, normalize_text, read, sha, verify, write, write_rows
from recognition import Recipe, STREAM, VOCAB, export, import_file, persian_tokenizer, strict

REPORT = "rnnt-transfer.json"
PARENT = "ctc-full-train.json"
PREFIXES = ("decoder.", "joiner.", "simple_am_proj.", "simple_lm_proj.")


def unpack(source, out, spec):
    # The last CTC checkpoint is deliberately excluded. Never import code from an input.
    name = f"PRIVATE-ctc-{spec['selected_step']:06}.pt"
    limits = {PARENT: 2, name: 512, "PRIVATE-encoder.pt": 192, pilot.TRAIN_MANIFEST: 64,
              "freeze/frozen.json": 8, "freeze/validation.jsonl": 8}
    dest = out / "PRIVATE-input"
    dest.mkdir()
    if source.is_dir() and not (source / name).is_file() and (source / "PRIVATE-ctc-recovery.tar.gz").is_file():
        source = source / "PRIVATE-ctc-recovery.tar.gz"

    def copy(member, stream, size):
        if not 0 < size <= limits[member] * 2**20:
            raise ValueError(f"Unexpected size for {member}")
        target = dest / member
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic(target, lambda sink: shutil.copyfileobj(stream, sink))
        del limits[member]

    if source.is_dir():
        for key in list(limits):
            path = source / key
            if not path.is_file():
                path = source / "PRIVATE-parent" / key
            if path.is_file():
                with path.open("rb") as stream:
                    copy(key, stream, path.stat().st_size)
    else:
        with tarfile.open(source, "r|gz") as archive:
            for member in archive:
                if member.name in limits:
                    if not member.isfile():
                        raise ValueError("Recovery member must be a regular file")
                    with archive.extractfile(member) as stream:
                        copy(member.name, stream, member.size)
                if not limits:
                    break
    if limits:
        raise ValueError(f"Use {spec['attempt']}/PRIVATE-ctc-recovery.tar.gz. Missing {sorted(limits)}")
    prior = read(verify(dest / PARENT, spec["report_sha256"]))
    best = min(prior["history"], key=ctc.rank)
    if (prior["attempt"] != spec["attempt"] or prior["status"] != "complete"
            or not prior["full_epoch_complete"] or prior["full_train_clips"] != 30411 or prior["test_scored"]
            or prior["durable_step"] != spec["durable_step"] or prior["selected_step"] != spec["selected_step"]
            or best["step"] != spec["selected_step"] or best["checkpoint"]["file"] != name
            or best["checkpoint"]["sha256"] != spec["checkpoint_sha256"]
            or not best["checkpoint"]["strict_model_reload"] or not prior["encoder_export"]["strict_single_encoder_reload"]
            or prior["encoder_export"]["sha256"] != spec["encoder_sha256"]):
        raise ValueError("Expected the completed CTC pass and its WER-selected encoder")
    verify(dest / name, spec["checkpoint_sha256"])
    verify(dest / "PRIVATE-encoder.pt", spec["encoder_sha256"])
    return dest, prior, best


class FeatureCache:
    """Cache only real unpadded FP32 filterbanks in CPU memory for the three passes."""
    def __init__(self, clips):
        self.base = Frontend(clips)
        self.cache = {}

    def batch(self, records):
        missing = [r for r in records if r["source_id"] not in self.cache]
        if missing:
            batch, lengths = self.base.batch(missing)
            for x, n, r in zip(batch, lengths.tolist(), missing, strict=True):
                self.cache[r["source_id"]] = x[:n].cpu().clone()
        items = [self.cache[r["source_id"]] for r in records]
        x = pad_sequence(items, batch_first=True, padding_value=math.log(1e-10))
        return x.cuda(), torch.tensor([len(t) for t in items], device="cuda")


def same_encoder(model, reference):
    state = model.encoder.state_dict()
    if state.keys() != reference.keys() or any(not torch.equal(v.cpu(), reference[k]) for k, v in state.items()):
        raise ValueError("Frozen encoder parameters or buffers changed")


def transfer(recipe, dest, prior, best, frontend, validation, sp, deadline, out):
    step = best["step"]
    state = load_state(ctc.checkpoint_path(dest, best), prior["identity"])
    handoff = load_state(dest / "PRIVATE-encoder.pt", prior["identity"])
    if (state["step"] != step or handoff["step"] != step
            or handoff["source_checkpoint_sha256"] != best["checkpoint"]["sha256"]
            or handoff["scope"] != "ctc_diagnostic_encoder_only"
            or len(handoff["model"]) != 455 or not all(k.startswith("encoder.") for k in handoff["model"])):
        raise ValueError("Encoder export does not belong to selected checkpoint")
    reference = {k.removeprefix("encoder."): v for k, v in handoff["model"].items()}
    baseline = ctc.AcousticControl(recipe)
    strict(baseline, state["model"])
    same_encoder(baseline, reference)
    ctc.set_step(baseline, step)
    measured = ctc.measure(baseline.cuda(), frontend, validation, sp, deadline, out / "PRIVATE-ctc-validation.jsonl")
    keys = ("word_errors", "reference_words", "character_errors", "reference_characters",
            "utterances", "empty_normalized_texts", "emitted_tokens", "exact_matches", "distinct_normalized_outputs")
    drift = [k for k in keys if measured[k] != best["validation"][k]]
    if drift:
        raise ValueError(f"Selected CTC validation did not reproduce: {drift}")
    del baseline, state
    print(f"CTC {step} reproduced | WER {measured['wer']:.2%} | CER {measured['cer']:.2%}", flush=True)

    fix_random_seed(CFG["seed"])
    model = recipe.single()
    strict(model.encoder, reference)
    model.encoder.requires_grad_(False).eval()
    ctc.set_step(model.encoder, step)
    same_encoder(model, reference)
    fresh = {k: list(v.shape) for k, v in model.state_dict().items() if not k.startswith("encoder.")}
    if (not all(k.startswith(PREFIXES) for k in fresh) or not VOCAB.issubset(fresh)
            or {k for k, shape in fresh.items() if 500 in shape} != VOCAB
            or any(fresh[k][0] != 500 for k in VOCAB)):
        raise ValueError("Unexpected predictor, joiner or vocabulary projection layout")
    coverage = dict(encoder_tensors=len(reference), encoder_elements=sum(v.numel() for v in reference.values()),
                    encoder_frozen=True, fresh_tensors=fresh, vocabulary_tensors=sorted(VOCAB),
                    ctc_head_transferred=False, english_rows_copied=0, optimizer_reset=True)
    return model.cuda(), reference, coverage, measured


@torch.no_grad()
def evaluate(model, recipe, frontend, validation, sp, deadline, path):
    model.eval()
    totals, loss_sum, texts = Counter(), Counter(), Counter()
    private = []
    for r in validation:
        ctc.check_time(deadline)
        x, lens = frontend.batch([r])
        _, values = losses(model, x, lens, [r])
        loss_sum.update(values)
        encoded, n = model.encoder(x, lens)
        if not 0 < n.item() <= encoded.size(1) or not torch.isfinite(encoded).all().item():
            raise FloatingPointError("Invalid encoder output in greedy evaluation")
        ids = recipe.greedy(model, encoded[:, :n.item()], max_sym_per_frame=1)
        ref, hyp = r["text_normalized"], normalize_text(sp.decode(ids))
        totals.update(ctc.error_counts(ref, hyp))
        totals.update(empty_normalized_texts=int(not hyp), empty_token_sequences=int(not ids),
                      exact_matches=int(hyp == ref), multi_token_utterances=int(len(ids) > 1),
                      single_token_utterances=int(len(ids) == 1), sos_eos_emissions=ids.count(1),
                      emitted_tokens=len(ids), reference_tokens=len(r["labels"]))
        texts[hyp] += 1
        private.append(dict(source_id=r["source_id"], reference=ref, hypothesis=hyp, ids=ids))
    write_rows(path, private)
    return dict(**totals, utterances=len(validation), distinct_normalized_outputs=len(texts),
                most_common_output_count=texts.most_common(1)[0][1],
                wer=totals["word_errors"]/totals["reference_words"],
                cer=totals["character_errors"]/totals["reference_characters"],
                mean_loss_per_utterance={k: v / len(validation) for k, v in loss_sum.items()})


def train_epoch(model, frontend, optimizer, scheduler, sampler, lookup, epoch, report, deadline):
    policy, spec = report["policy"], report["transfer_policy"]
    previous = spec["previous_pilot"]
    scheduler.step_epoch(epoch)
    sampler.set_epoch(epoch)
    fix_random_seed(policy["seed"] + epoch)
    model.train()
    model.encoder.eval()
    used, sums = Counter(), Counter()
    order = hashlib.sha256()
    peak = 0.0
    count = 0
    for batch in sampler:
        ctc.check_time(deadline)
        ids = [cut.id for cut in batch]
        records = [lookup[k] for k in ids]
        if not records or sum(r["duration_seconds"] for r in records) > policy["max_batch_seconds"] + 1e-6:
            raise ValueError("Invalid duration batch")
        step = report["optimizer_steps"] + 1
        x, lens = frontend.batch(records)
        frames = ((lens - 7) // 2 + 1) // 2
        if any(len(r["labels"]) > n for r, n in zip(records, frames.tolist(), strict=True)):
            raise ValueError("A training target exceeds greedy frame capacity")
        labels = k2.RaggedTensor([r["labels"] for r in records]).to(x.device)
        optimizer.zero_grad()
        simple, pruned = model(x=x, x_lens=lens, y=labels, prune_range=FIT["prune_range"],
                               am_scale=FIT["am_scale"], lm_scale=FIT["lm_scale"])
        fraction = min(1., step / spec["loss_warmup_steps"])
        loss = (1 - (1 - FIT["simple_scale"]) * fraction) * simple + (.1 + .9 * fraction) * pruned
        values = torch.stack([simple.detach(), pruned.detach(), loss.detach()]).tolist()
        if not all(math.isfinite(v) for v in values):
            raise FloatingPointError(f"Nonfinite loss before update {step}")
        loss.backward()
        if any(p.grad is not None for p in model.encoder.parameters()):
            raise ValueError("Unexpected gradient on the frozen encoder")
        grads = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
        norm = torch.stack(grads).norm().item() if grads else 0
        if not math.isfinite(norm) or norm <= 0:
            raise FloatingPointError(f"Nonfinite or zero gradient before update {step}")
        proof = {}
        if step == report["resumed_step"] + 1:
            for name in ("decoder", "joiner", "simple_am_proj", "simple_lm_proj"):
                param = next((p for p in getattr(model, name).parameters() if p.grad is not None
                              and torch.count_nonzero(p.grad).item()), None)
                if param is None:
                    raise FloatingPointError(f"No nonzero gradient for {name}")
                proof[name] = param, param.detach().clone()
        for name in ("decoder", "joiner", "simple_am_proj", "simple_lm_proj"):
            ctc.set_step(getattr(model, name), step)
        scheduler.step_batch(step)
        optimizer.step()
        if proof:
            changes = {name: (p.detach() - before).abs().max().item() for name, (p, before) in proof.items()}
            if not all(math.isfinite(x) and x > 0 for x in changes.values()):
                raise FloatingPointError("Missing or non-finite trainable component update")
            report["first_update_this_attempt"] = dict(step=step, gradient_norm=norm,
                max_absolute_change=changes, loss=values[2], learning_rate=optimizer.param_groups[0]["lr"])
        report["optimizer_steps"] = step
        sums.update(dict(zip(("simple", "pruned", "weighted"), values, strict=True)))
        peak = max(peak, norm)
        used.update(ids)
        order.update((",".join(ids) + "\n").encode())
        count += len(ids)
        if step % policy["progress_updates"] == 0 or count == len(lookup):
            done = (epoch + count / len(lookup)) / policy["passes"]
            print(f"[{'#'*int(24*done):.<24}] {done:.1%} | pass {epoch+1}/{policy['passes']}"
                  f" | step {step}/{previous['steps'][-1]} | weighted loss {sums['weighted']/count:.3f}", flush=True)
    if (used != Counter(lookup.keys()) or order.hexdigest() != previous["batch_order_sha256"][epoch]
            or step != previous["steps"][epoch] or {v["step"] for v in optimizer.state.values()} != {step}):
        raise ValueError("Train coverage, batch schedule or optimizer counter mismatch")
    return dict(train_clips=count, train_loss_per_clip={k: v/count for k, v in sums.items()},
                batch_order_sha256=order.hexdigest(), peak_gradient_norm=peak, lr=optimizer.param_groups[0]["lr"])


def checkpoint_path(folder, entry):
    name = f"PRIVATE-rnnt-{entry['step']:06}.pt"
    if entry["checkpoint"]["file"] != name or not entry["checkpoint"]["strict_model_reload"]:
        raise ValueError("Invalid RNN-T checkpoint receipt")
    return verify(folder / name, entry["checkpoint"]["sha256"])


def save_checkpoint(out, model, recipe, optimizer, scheduler, entry, identity):
    step = entry["step"]
    path = out / f"PRIVATE-rnnt-{step:06}.pt"
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    state = dict(model=weights, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 step=step, completed_passes=entry["passes"], identity=identity, validation=entry["validation"])
    atomic(path, lambda stream: torch.save(state, stream))
    saved = load_state(path, identity)
    strict(recipe.single(), saved["model"])
    if any(not torch.equal(v, saved["model"][k]) for k, v in weights.items()):
        raise ValueError("Strict reload differs from in-memory RNN-T parameters")
    return dict(file=path.name, sha256=sha(path), strict_model_reload=True)


def resume(folder, out, report, model, optimizer, scheduler):
    receipts = sorted(folder.glob("progress-[0-9][0-9].json"))
    if not receipts:
        raise ValueError("RESUME_DIR needs a completed RNN-T pass and progress-NN.json")
    saved = read(receipts[-1])
    history = saved["history"]
    n = len(history) - 1
    plan = report["transfer_policy"]["previous_pilot"]
    if (saved["identity"] != report["identity"] or not 1 <= n <= report["policy"]["passes"]
            or [e["step"] for e in history] != [0] + plan["steps"][:n]
            or [e["passes"] for e in history] != list(range(n+1))
            or [e["batch_order_sha256"] for e in history[1:]] != plan["batch_order_sha256"][:n]
            or saved["durable_step"] != history[-1]["step"]):
        raise ValueError("Resume attempt does not match the pinned transfer")
    latest = history[-1]
    for entry in (latest, min(history[1:], key=ctc.rank)):
        src = checkpoint_path(folder, entry)
        if not (out / src.name).exists():
            with src.open("rb") as stream:
                atomic(out / src.name, lambda sink: shutil.copyfileobj(stream, sink))
            checkpoint_path(out, entry)
    state = load_state(checkpoint_path(out, latest), report["identity"])
    step = latest["step"]
    if state["step"] != step or state["completed_passes"] != n or state["validation"] != latest["validation"]:
        raise ValueError("Inconsistent pass boundary")
    strict(model, state["model"])
    for name in ("decoder", "joiner", "simple_am_proj", "simple_lm_proj"):
        ctc.set_step(getattr(model, name), step)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if ({v["step"] for v in optimizer.state.values()} != {step}
            or (scheduler.batch, scheduler.epoch) != (step, n-1)):
        raise ValueError("ScaledAdam/Eden cursor mismatch")
    report.update(history=history, resume_attempt=saved["attempt"], resumed_step=step,
                  optimizer_steps=step, durable_step=step)
    return n


def publish(args, report, recipe, parent, sources):
    out = args.out
    best, last = min(report["history"][1:], key=ctc.rank), report["history"][-1]
    path = checkpoint_path(out, best)
    state = load_state(path, report["identity"])
    if state["step"] != best["step"] or state["validation"] != best["validation"]:
        raise ValueError("Selected RNN-T checkpoint differs from the validation receipt")
    target = out / "PRIVATE-persian-recognizer.pt"
    coverage = {}

    def save(stream):
        coverage.update(export(recipe, best["checkpoint"]["sha256"], state["model"], stream,
                               scope="cv27_frozen_encoder_rnnt_pilot_quality_open"))
    atomic(target, save)
    exported = load_state(target)
    strict(recipe.single(), exported["model"])
    if any(not torch.equal(v, exported["model"][k]) for k, v in state["model"].items()):
        raise ValueError("Exported recognizer differs from selected checkpoint")
    write(out / "export-coverage.json", coverage)
    report.update(selected_step=best["step"], recognizer_export=dict(
        file=target.name, sha256=sha(target), tensors=len(coverage["exported"]),
        strict_single_reload=True, strict_surt_recipient_load=coverage["strict_surt_recipient_load"],
        coverage_sha256=sha(out / "export-coverage.json"), approved_for_multispeaker_training=False))
    comparisons = {}
    for baseline, scores in (("initial", report["history"][0]["validation"]),
                             ("previous_pilot", report["transfer_policy"]["previous_pilot"]),
                             ("ctc_selected", report["ctc_validation"])):
        for label, entry in (("selected", best), ("last", last)):
            val = entry["validation"]
            if any(val[k] != scores[k] for k in ("reference_words", "reference_characters")):
                raise ValueError("Inconsistent validation reference counts")
            comparisons[f"{label}_vs_{baseline}"] = {
                k + "_reduction": scores[k] - val[k] for k in ("word_errors", "character_errors")}
    report["validation_comparisons"] = comparisons
    report["status"] = "complete"
    write(out / REPORT, report)
    files = {file.name: file for file in (target, path, checkpoint_path(out, last), out / REPORT,
             out / "run.json", out / "export-coverage.json", out / f"progress-{last['passes']:02}.json")}
    files.update({"source/" + p.name: p for p in sources})
    files.update({"tokenizer/" + name: FA / name for name in ("bpe.model", "tokens.txt")})
    for name in (PARENT, pilot.TRAIN_MANIFEST, "freeze/validation.jsonl", "freeze/frozen.json"):
        files["parent/" + name] = parent / name

    def bundle(stream):
        with tarfile.open(fileobj=stream, mode="w:gz", compresslevel=1) as archive:
            for name, file in files.items():
                archive.add(file, arcname=name, recursive=False)
    recovery = out / "PRIVATE-rnnt-recovery.tar.gz"
    atomic(recovery, bundle)
    write(out / "bundle-index.json", dict(report_sha256=sha(out / REPORT), recovery_sha256=sha(recovery)))
    print(f"Selected RNN-T step {best['step']} | latest {last['step']} | test untouched", flush=True)
    print(f"Private recovery {recovery}", flush=True)


def run(args, report, start):
    out = args.out
    spec = read(args.transfer_policy)
    policy = read(verify(args.policy, spec["control_policy_sha256"]))
    if (head(ROOT) != policy["training_project_sha"] or CFG["icefall_revision"] != policy["icefall_sha"]
            or policy["seed"] != CFG["seed"] or policy["pilot_report_sha256"] != spec["previous_pilot"]["report_sha256"]):
        raise ValueError("Wrong pinned checkout, seed or comparison")
    env = runtime()
    torch.cuda.reset_peak_memory_stats()
    recipe = Recipe(args.icefall)
    sp, _ = persian_tokenizer()
    parent, prior, best = unpack(args.pilot, out, spec)
    pins = prior["identity"]
    sources = (Path(__file__), args.transfer_policy, args.policy, Path(ctc.__file__), Path(pilot.__file__))
    for path in sources[2:]:
        verify(path, pins["source_hashes"][path.name])
    identity = dict(project_sha=head(ROOT), icefall_sha=CFG["icefall_revision"], seed=CFG["seed"],
                    versions=env["versions"], precision=env["precision"], tokenizer_sha256=FA_PIN["sha256"])
    if any(pins[key] != value for key, value in identity.items()):
        raise ValueError("Runtime differs from selected CTC run")
    identity.update(source_hashes={p.name: sha(p) for p in sources}, ctc_report_sha256=spec["report_sha256"],
                    encoder_sha256=spec["encoder_sha256"], ctc_step=best["step"],
                    ctc_checkpoint_sha256=spec["checkpoint_sha256"], archive_sha256=pins["archive_sha256"],
                    frozen_sha256=pins["frozen_sha256"], validation_sha256=pins["validation_sha256"],
                    train_subset_sha256=spec["train_subset_sha256"])
    receipt, train, _, validation = ctc.load_splits(parent, parent / "freeze", identity, policy, sp)
    report.update(identity=identity, policy=dict(policy, session_seconds=spec["session_seconds"]), transfer_policy=spec,
                  environment=env, quality_gate=receipt["quality_gate"], data=dict(train_clips=len(train),
                  validation=prior["data"]["validation"], limitations=prior["data"]["limitations"]),
                  scorer="Icefall greedy max_sym_per_frame=1, normalized Persian, non-space chars",
                  resume_attempt=None, resumed_step=0, optimizer_steps=0, durable_step=0, history=[])
    candidates = [args.clips, args.pilot.parent / "PRIVATE-clips"]
    candidates += [p.parent / "cache/clips" for p in args.pilot.parents if p.name == "ctc-controls"]
    records = train + validation
    root = max(candidates, key=lambda p: sum((p / r["source_id"]).is_file() for r in records) if p.is_dir() else 0)
    clips, report["clips_restored"] = pilot.audit_clip_root(root, args.archive, out, records)
    if shutil.disk_usage(out).free < spec["min_free_bytes"]:
        raise OSError("Need 2 GiB free after restoring the 4,256 clips. Use a fresh session.")
    frontend = FeatureCache(clips)
    write(out / "run.json", dict(identity=identity, environment=env, command=sys.argv,
                                 feature_options=frontend.base.options, clip_root=str(clips)))
    compute = time.monotonic()
    deadline = compute + spec["session_seconds"]
    model, reference, coverage, measured = transfer(recipe, parent, prior, best, frontend, validation, sp, deadline, out)
    report.update(transfer=coverage, ctc_validation=measured, ctc_counts_reproduced=True)
    upstream = import_file("rnnt_scaled_adam", verify(args.icefall / STREAM / "optim.py",
                                                     policy["upstream_optimizer_sha256"]))
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not params or not all(k.startswith(PREFIXES) for k, _ in params):
        raise ValueError("Unexpected trainable parameters")
    optimizer = upstream.ScaledAdam([p for _, p in params], lr=policy["base_lr"],
                                    clipping_scale=policy["clipping_scale"], parameters_names=[[k for k, _ in params]])
    scheduler = upstream.Eden(optimizer, **policy["eden"])
    lookup = {r["source_id"]: r for r in train}
    sampler = ctc.sampler_for(train, policy)

    def validate(step):
        same_encoder(model, reference)
        val = evaluate(model, recipe, frontend, validation, sp, deadline, out / f"PRIVATE-val-{step:06}.jsonl")
        print(f"RNN-T step {step} | WER {val['wer']:.2%} | CER {val['cer']:.2%} | empty {val['empty_normalized_texts']}"
              f" | one token {val['single_token_utterances']} | multi {val['multi_token_utterances']}"
              f" | distinct {val['distinct_normalized_outputs']}/{len(validation)}", flush=True)
        return val

    if args.resume_dir:
        completed = resume(args.resume_dir, out, report, model, optimizer, scheduler)
        measured = validate(report["resumed_step"])
        saved = report["history"][-1]["validation"]
        if any(saved[k] != v for k, v in measured.items() if k != "mean_loss_per_utterance"):
            raise ValueError("Resumed RNN-T does not reproduce its validation")
        report["resume_counts_reproduced"] = True
        write(out / f"progress-{completed:02}.json", report)
    else:
        completed = 0
        scheduler.step_epoch(0)
        report["history"].append(dict(step=0, passes=0, validation=validate(0)))
        write(out / "baseline.json", report)
    for epoch in range(completed, policy["passes"]):
        metrics = train_epoch(model, frontend, optimizer, scheduler, sampler, lookup, epoch, report, deadline)
        step = report["optimizer_steps"]
        entry = dict(step=step, passes=epoch+1, validation=validate(step), **metrics)
        same_encoder(model, reference)
        entry["checkpoint"] = save_checkpoint(out, model, recipe, optimizer, scheduler, entry, identity)
        report["history"].append(entry)
        report.update(durable_step=step, elapsed_seconds=time.monotonic()-start, compute_seconds=time.monotonic()-compute,
                      peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
        write(out / f"progress-{epoch+1:02}.json", report)
        print(f"Strict reload OK | durable step {step}", flush=True)
    report.update(elapsed_seconds=time.monotonic()-start, compute_seconds=time.monotonic()-compute,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    publish(args, report, recipe, parent, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "policy", "transfer-policy", "clips", "archive", "icefall", "out", "resume-dir"):
        parser.add_argument("--" + name, type=Path, required=name != "resume-dir")
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized or not Path("/kaggle/input").is_dir():
        parser.error("Use the authorized private Kaggle cell only")
    report = dict(scope="cv27_rnnt_frozen_encoder_transfer", status="running", attempt=args.out.name,
                  test_scored=False, quality_gate="OPEN")
    start = time.monotonic()
    try:
        run(args, report, start)
    except Exception as exc:
        traceback.print_exc()
        report.update(status="incomplete", failure_type=type(exc).__name__, elapsed_seconds=time.monotonic()-start)
        write(args.out / ("bundle-failure.json" if (args.out / REPORT).exists() else REPORT), report)
        print(f"Stopped after {report.get('optimizer_steps', 0)} updates | {exc}", flush=True)
        return 2
    finally:
        print(f"Share only the aggregate report: {args.out / REPORT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
