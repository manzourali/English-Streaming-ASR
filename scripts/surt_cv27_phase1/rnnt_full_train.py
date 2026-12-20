"""Run one full supervised CV27 epoch from a pinned transfer or joint checkpoint."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import random
import shutil
import sys
import tarfile
import time
import traceback

from lhotse.utils import fix_random_seed
import torch

import ctc_control as ctc
import ctc_full_train as full
import pilot_output_audit as pilot
import rnnt_transfer as transfer
from fit import Frontend, load_frozen, load_state, losses, runtime
from phase_common import CFG, FA, FA_PIN, ROOT, atomic, head, read, sha, verify, write
from recognition import Recipe, STREAM, export, import_file, persian_tokenizer, strict

REPORT = "rnnt-full-train.json"
BUNDLE = "PRIVATE-rnnt-full-recovery.tar.gz"


def copy_verified(source, dest, digest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as stream:
        atomic(dest, lambda sink: shutil.copyfileobj(stream, sink))
    verify(dest, digest)


def recover(source, files):
    """Copy only named, bounded data files. Never import scripts from a bundle."""
    pending = dict(files)
    if source.is_dir():
        for name, (target, digest, limit) in files.items():
            alt = name.removeprefix("parent/")
            for path in (source / name, source / "PRIVATE-input" / alt, source / "PRIVATE-parent" / alt):
                if path.is_file() and 0 < path.stat().st_size <= limit * 2**20:
                    copy_verified(path, target, digest)
                    del pending[name]
                    break
    else:
        with tarfile.open(source, "r|gz") as archive:
            for item in archive:
                if item.name not in pending:
                    continue
                target, digest, limit = pending.pop(item.name)
                if not item.isfile() or not 0 < item.size <= limit * 2**20:
                    raise ValueError(f"Invalid input member {item.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as stream:
                    atomic(target, lambda sink: shutil.copyfileobj(stream, sink))
                verify(target, digest)
                if not pending:
                    break
    if pending:
        raise ValueError(f"Wrong saved output. Missing {sorted(pending)} in {source}")


def parent_report(spec):
    if spec.get("expanded_epoch", 1) > 1:
        return "rnnt-expanded.json"
    epoch = spec.get("encoder_epoch", 0)
    if not epoch:
        return transfer.REPORT
    return "rnnt-full-train.json" if epoch == 1 else f"rnnt-epoch{epoch}.json"


def word_rank(entry):
    return entry["validation"]["word_errors"], entry["step"]


def selected(report, history):
    # A previous winner may precede the checkpoint that completed the pass.
    if "previous_best" in report:
        return min([report["previous_best"], *history], key=word_rank)
    return min(history, key=ctc.rank)


def previous_winner(prior):
    pool = list(prior["history"])
    if "previous_best" in prior:
        pool.append(prior["previous_best"])
    return min(pool, key=word_rank)


def winner_identity(parent, prior, spec):
    # A carried winner still has the identity of the epoch that wrote it.
    if "winner_origin" not in spec:
        return prior["identity"]
    pin = spec["winner_origin"]
    origin = read(verify(parent / pin["report"], pin["sha256"]))
    best = previous_winner(prior)
    if (origin["status"] != "complete" or origin["test_scored"] or origin["selected_parent"]
            or origin["selected_step"] != best["step"]
            or not any(all(row[k] == best[k] for k in ("step", "validation", "checkpoint"))
                       for row in origin["history"])):
        raise ValueError("Carried winner does not match the reviewed origin report")
    return origin["identity"]


def inputs(args, spec, env, sp):
    parent = args.out / "PRIVATE-parent"
    frozen = parent / "freeze"
    # The report hash establishes the original tokenizer, manifests and source hashes.
    continuing = "encoder_step_origin" in spec
    parent_name = parent_report(spec)
    report_path = parent / parent_name
    print(f"Verifying {parent_name} and the step {spec['start_step']} checkpoint", flush=True)
    recover(args.rnnt, {parent_name: (report_path, spec["report_sha256"], 2)})
    prior = read(report_path)
    pins, entry = prior["identity"], prior["history"][-1]
    policy = prior["parent_policy"] if continuing else prior["policy"]
    if continuing:
        old = prior["policy"]
        previous_config = "rnnt_full_train.json" if spec["encoder_epoch"] == 1 else f"rnnt_epoch{spec['encoder_epoch']}.json"
        if (not prior["full_epoch_complete"] or prior["collapse_guard"]
                or prior["selected_parent"] != ("winner_origin" in spec)
                or prior["full_train_clips"] != spec["train_clips"] or prior["durable_step"] != spec["start_step"]
                or pins["train_sha256"] != spec["full_train_sha256"] or entry["interval"] != spec["previous_interval"]
                or old.get("encoder_step_origin", old["start_step"]) != spec["encoder_step_origin"] or old["head_epoch"] + 1 != spec["head_epoch"]
                or old["sampler_epoch"] + 1 != spec["sampler_epoch"] or old["encoder_base_lr"] != spec["encoder_base_lr"]
                or old["encoder_start"] != spec["encoder_start"] or old.get("encoder_epoch", 0) + 1 != spec["encoder_epoch"]
                or pins["source_hashes"]["rnnt_full_train.py"] != spec["previous_runner_sha256"]
                or pins["source_hashes"][previous_config] != spec["previous_config_sha256"]):
            raise ValueError("Expected the complete previous joint epoch with the reviewed optimizer state")
    elif not prior["ctc_counts_reproduced"]:
        raise ValueError("Transfer did not reproduce its CTC baseline")
    if (prior["status"] != "complete" or prior["test_scored"]
            or prior["attempt"] != spec["attempt"] or prior["selected_step"] != spec.get("best_step", spec["start_step"])
            or entry["step"] != spec["start_step"] or entry["checkpoint"]["sha256"] != spec["checkpoint_sha256"]
            or pins["ctc_report_sha256"] != spec["ctc_report_sha256"] or pins["project_sha"] != head(ROOT)
            or pins["icefall_sha"] != CFG["icefall_revision"] or pins["seed"] != CFG["seed"]
            or pins["versions"] != env["versions"] or pins["precision"] != env["precision"]
            or pins["tokenizer_sha256"] != FA_PIN["sha256"]):
        raise ValueError("Inputs or runtime differ from the approved single-talker experiment")
    for module in (transfer, pilot, ctc):
        path = Path(module.__file__)
        verify(path, pins["source_hashes"][path.name])
    checkpoint = entry["checkpoint"]["file"]
    members = {
        checkpoint: (parent / checkpoint, spec["checkpoint_sha256"], 512),
        "parent/freeze/frozen.json": (frozen / "frozen.json", pins["frozen_sha256"], 8),
        "parent/freeze/validation.jsonl": (frozen / "validation.jsonl", pins["validation_sha256"], 8),
        "parent/" + pilot.TRAIN_MANIFEST: (parent / pilot.TRAIN_MANIFEST, pins["train_subset_sha256"], 64),
    }
    if "best_step" in spec:
        best = previous_winner(prior)
        if (best["step"] != spec["best_step"] or best["checkpoint"]["sha256"] != spec["best_checkpoint_sha256"]
                or not best["checkpoint"]["strict_model_reload"] or not entry["checkpoint"]["strict_model_reload"]
                or spec["selection"] != "fewest_word_errors_then_earliest_step"):
            raise ValueError("The previous WER winner or final checkpoint requires review")
        name = f"PRIVATE-rnnt-{best['step']:06}.pt"
        members[name] = (parent / name, spec["best_checkpoint_sha256"], 512)
        if "winner_origin" in spec:
            pin = spec["winner_origin"]
            previous_origin = prior["policy"].get("winner_origin")
            if (Path(pin["report"]).name != pin["report"]
                    or (previous_origin and pin != previous_origin)
                    or (not previous_origin and pin["sha256"] != pins["parent_report_sha256"])):
                raise ValueError("Invalid origin for the previous winner")
            members["parent/" + pin["report"]] = (parent / pin["report"], pin["sha256"], 2)
    target = frozen / "train.jsonl"
    if continuing:
        members["parent/freeze/train.jsonl"] = (target, spec["full_train_sha256"], 128)
    recover(args.rnnt, members)
    if not continuing and args.train is None:
        raise ValueError("Supply the original full-train manifest for the first joint epoch")
    if not continuing and args.train.name == "train.jsonl" and args.train.is_file():
        copy_verified(args.train, target, spec["full_train_sha256"])
    elif not continuing:
        recover(args.train, {"freeze/train.jsonl": (target, spec["full_train_sha256"], 128)})
    receipt, subset, _, validation = ctc.load_splits(parent, frozen, pins, policy, sp)
    train = load_frozen(frozen, "train")
    lookup = full.validate_train(train, subset, validation, receipt, sp, dict(policy, train_clips=spec["train_clips"]))
    return parent, prior, receipt, train, lookup, validation


def schedule(train, policy, spec):
    # The sampler advances once per full pass, independently of both Eden schedulers.
    quarters, parts = full.plan_epoch(train, policy, dict(spec, completed_passes=spec["sampler_epoch"]))
    if spec["full_epochs"] != 1 or ("ctc_batches" in spec and
            [p["batch_order_sha256"] for p in quarters] != spec["ctc_batches"]):
        raise ValueError("Unexpected full-train schedule")
    n = spec["first_check_updates"]
    parts = [parts[0][:n], parts[0][n:], *parts[1:]]
    if "control_boundaries" in spec:
        # Match A's RNG restart points and update count before finishing the larger pass.
        batches = [batch for part in parts for batch in part]
        cuts = [0] + [step - spec["start_step"] for step in spec["control_boundaries"]] + [len(batches)]
        if (cuts != sorted(set(cuts)) or spec["control_boundaries"][-1] != spec["expansion"]["matched_step"]):
            raise ValueError("Cannot match the control before the end of the expanded pass")
        parts = [batches[a:b] for a, b in zip(cuts, cuts[1:])]
    plan, step, seen = [], spec["start_step"], 0
    for i, batches in enumerate(parts, 1):
        ids = [[cut.id for cut in batch] for batch in batches]
        digest = hashlib.sha256("".join(",".join(batch) + "\n" for batch in ids).encode()).hexdigest()
        count = sum(map(len, ids))
        step += len(ids)
        seen += count
        plan.append(dict(interval=i, step=step, train_clips=count, cumulative_clips=seen,
                         seed=policy["seed"] + 10000 * i + spec["head_epoch"], batch_order_sha256=digest))
    if "expansion" in spec:
        extra = {r["source_id"] for r in train if r.get("origin") == "validated.tsv"}
        added, seconds = 0, 0.
        for item, piece in zip(plan, parts, strict=True):
            added += sum(c.id in extra for batch in piece for c in batch)
            seconds += sum(c.duration for batch in piece for c in batch)
            item.update(cumulative_added_clips=added, cumulative_audio_seconds=seconds)
    return plan, parts


def optimizers(model, upstream, policy, spec):
    groups = {"head": [], "encoder": []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if not name.startswith(("encoder.", *transfer.PREFIXES)):
            raise ValueError(f"Unexpected parameter {name}")
        groups["encoder" if name.startswith("encoder.") else "head"].append((name, param))
    if not all(groups.values()):
        raise ValueError("Both the encoder and the transducer heads must be trainable")
    result = {}
    for key, group in groups.items():
        lr = policy["base_lr"] if key == "head" else spec["encoder_base_lr"]
        opt = upstream.ScaledAdam([p for _, p in group], lr=lr, clipping_scale=policy["clipping_scale"],
                                  parameters_names=[[name for name, _ in group]])
        result[key] = (opt, upstream.Eden(opt, **policy["eden"]))
    return result


def check_cursor(pair, count, epoch):
    opt, scheduler = pair
    if (scheduler.batch, scheduler.epoch) != (count, epoch) or {v["step"] for v in opt.state.values()} != {count}:
        raise ValueError("ScaledAdam or Eden counter mismatch")


def encoder_updates(step, spec):
    # Encoder training started after the first three head-only passes.
    return step - spec.get("encoder_step_origin", spec["start_step"])


def restore(model, opts, path, identity, entry, spec):
    state = load_state(path, identity)
    step = entry["step"]
    if state["step"] != step or state["validation"] != entry["validation"]:
        raise ValueError("Checkpoint does not match the saved validation receipt")
    strict(model, state["model"])
    opts["head"][0].load_state_dict(state["optimizer"])
    opts["head"][1].load_state_dict(state["scheduler"])
    at_parent = step == spec["start_step"]
    if at_parent and "encoder_step_origin" not in spec:
        check_cursor(opts["head"], step, spec["head_epoch"] - 1)
        opts["head"][1].step_epoch(spec["head_epoch"])
        opts["encoder"][1].step_epoch(0)
    else:
        expected_interval = spec["previous_interval"] if at_parent else entry["interval"]
        if state["interval"] != expected_interval:
            raise ValueError("Mismatched interval")
        opts["encoder"][0].load_state_dict(state["encoder_optimizer"])
        opts["encoder"][1].load_state_dict(state["encoder_scheduler"])
        check_cursor(opts["head"], step, spec["head_epoch"] - int(at_parent))
        check_cursor(opts["encoder"], encoder_updates(step, spec), spec.get("encoder_epoch", 0) - int(at_parent))
        if at_parent:
            opts["head"][1].step_epoch(spec["head_epoch"])
            opts["encoder"][1].step_epoch(spec["encoder_epoch"])
    set_counts(model, step, spec)


def set_counts(model, step, spec):
    ctc.set_step(model, step)
    ctc.set_step(model.encoder, spec["encoder_start"] + encoder_updates(step, spec))


def batch_probe(recipe, model, frontend, train, lookup, report, deadline):
    """Time the same train prefix in both orders without touching either optimizer."""
    spec, policy = report["policy"], report["parent_policy"]
    probe = spec["batch_probe"]
    limits, count = probe["seconds"], probe["train_clips"]
    if limits[0] != policy["max_batch_seconds"]:
        raise ValueError("Probe baseline differs from training")
    plans, results, reference = {}, {}, None
    for limit in limits:
        _, parts = schedule(train, dict(policy, max_batch_seconds=limit), spec)
        ids, batches = [], []
        for part in parts:
            for cuts in part:
                batch = [c.id for c in cuts[:count-len(ids)]]
                ids.extend(batch)
                batches.append([lookup[name] for name in batch])
                if len(ids) == count:
                    break
            if len(ids) == count:
                break
        if len(ids) != count or (reference is not None and ids != reference):
            raise ValueError("Batch comparison requires identical train clips and order")
        reference = ids
        plans[limit] = batches
        results[str(limit)] = dict(planned_epoch_updates=sum(map(len, parts)), batches=len(batches), seconds=[])

    def measure(limit):
        trial = recipe.single().cuda()
        trial.load_state_dict(model.state_dict(), strict=True)
        set_counts(trial, report["optimizer_steps"], spec)
        trial.train()
        fix_random_seed(policy["seed"])
        batches = plans[limit]
        for i, records in enumerate([batches[0], *batches]):
            ctc.check_time(deadline)
            if i == 1:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
            trial.zero_grad(set_to_none=True)
            x, lens = frontend.batch(records)
            loss, _ = losses(trial, x, lens, records)
            loss.backward()
            norm = torch.stack([p.grad.detach().norm() for p in trial.parameters() if p.grad is not None]).norm().item()
            if not math.isfinite(norm) or norm <= 0:
                raise FloatingPointError("Invalid probe gradient")
        torch.cuda.synchronize()
        return time.perf_counter()-start, torch.cuda.max_memory_allocated()

    for limit in [*limits, *reversed(limits)]:
        result = results[str(limit)]
        if "failure" in result:
            continue
        try:
            elapsed, peak = measure(limit)
        except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:
            if limit == limits[0]:
                raise
            result["failure"] = type(exc).__name__
            print(f"Batch probe | {limit}s failed | {type(exc).__name__} | keeping {limits[0]}s", flush=True)
            continue
        result["seconds"].append(elapsed)
        result["peak_bytes_including_training_model"] = max(result.get("peak_bytes_including_training_model", 0), peak)
        print(f"Batch probe | {limit}s | {count} train clips in {elapsed:.2f}s | no optimizer updates", flush=True)
    torch.cuda.reset_peak_memory_stats()
    a, b = [results[str(limit)] for limit in limits]
    ratio = sum(a["seconds"])/sum(b["seconds"]) if "failure" not in b else None
    return dict(train_clips=count, order_sha256=hashlib.sha256("\n".join(reference).encode()).hexdigest(),
                optimizer_updates=0, training_seconds_limit=limits[0], forward_backward_speedup=ratio, results=results)


def mask_train_features(x, lengths, cfg, rng):
    """Light time/frequency masking of the private batch copy, excluding padding."""
    if cfg["fill"] != "utterance_mean" or x.size(-1) != 80:
        raise ValueError("Unexpected SpecAugment contract")
    for row, n in zip(x, lengths, strict=True):
        valid = row[:n]
        mean = valid.mean()
        cap = min(cfg["max_frames_per_mask"], int(n * cfg["max_fraction_per_mask"]))
        for _ in range(cfg["time_masks"]):
            width = rng.randint(0, cap)
            if width:
                start = rng.randint(0, n-width)
                valid[start:start+width, :] = mean
        for _ in range(cfg["frequency_masks"]):
            width = rng.randint(1, cfg["max_frequency_bins"])
            start = rng.randint(0, valid.size(1)-width)
            valid[:, start:start+width] = mean


def train_interval(model, opts, frontend, batches, lookup, plan, report, deadline):
    spec = report["policy"]
    limit = spec.get("max_batch_seconds", report["parent_policy"]["max_batch_seconds"])
    model.train()
    fix_random_seed(plan["seed"])
    augment = report.get("arm") == "B"
    if augment:
        cfg = spec["specaugment_ab"]
        mask_rng = random.Random(plan["seed"] + cfg["seed_offset"])
    if "speed" in spec:
        speed_rng = random.Random(plan["seed"] + spec["speed"]["seed_offset"])
        speed_counts = Counter()
    totals, peak, seen = Counter(), 0., 0
    started = time.monotonic()
    initial = report["optimizer_steps"]
    for batch in batches:
        ctc.check_time(deadline)
        records = [lookup[c.id] for c in batch]
        if sum(r["duration_seconds"] for r in records) > limit + 1e-6:
            raise ValueError("Batch exceeds the duration budget")
        if "speed" in spec:
            x, lens, factors = frontend.training_batch(records, speed_rng, limit)
            speed_counts.update(factors)
        else:
            x, lens = frontend.batch(records)
        if augment:
            if any(r["split"] != "train" for r in records):
                raise ValueError("Only training records can be masked")
            mask_train_features(x, lens.tolist(), cfg, mask_rng)
        if any(len(r["labels"]) > n for r, n in zip(records, (((lens-7)//2+1)//2).tolist(), strict=True)):
            raise ValueError("A training target exceeds greedy frame capacity")
        for opt, _ in opts.values():
            opt.zero_grad()
        step = report["optimizer_steps"] + 1
        # The step-4412 parent has already completed the 2000-step loss warmup.
        loss, values = losses(model, x, lens, records)
        loss.backward()
        norms, before = {}, {}
        for key, (opt, sched) in opts.items():
            grads = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
            norm = torch.stack([p.grad.detach().norm() for p in grads]).norm().item() if grads else 0
            if not math.isfinite(norm) or norm <= 0:
                raise FloatingPointError(f"Invalid {key} gradient before step {step}")
            norms[key] = norm
            if step == initial + 1:
                p = next(p for p in grads if torch.count_nonzero(p.grad).item())
                before[key] = p, p.detach().clone()
            sched.step_batch(step if key == "head" else encoder_updates(step, spec))
        set_counts(model, step, spec)
        for opt, _ in opts.values():
            opt.step()
        if before:
            changed = {k: (p.detach()-v).abs().max().item() for k, (p, v) in before.items()}
            if not all(math.isfinite(v) and v > 0 for v in changed.values()):
                raise FloatingPointError("No finite update on both parts of the recognizer")
            proof = dict(step=step, max_absolute_change=changed, gradient_norm=norms)
            report["latest_update_proof"] = proof
        report["optimizer_steps"] = step
        seen += len(records)
        totals.update(values)
        peak = max(peak, *norms.values())
        if step == initial + 1 or step % 25 == 0 or step == plan["step"]:
            end = report["plan"][-1]["step"]
            eta = (end - step) * (time.monotonic() - started) / (step - initial) / 60
            ratio = (step - spec["start_step"]) / (end - spec["start_step"])
            print(f"[{'#'*int(24*ratio):.<24}] {ratio:.1%} | step {step}/{end} | loss {totals['combined']/seen:.2f}"
                  f" | update ETA {eta:.1f} min plus validation and saving", flush=True)
    if seen != plan["train_clips"] or step != plan["step"]:
        raise ValueError("Training interval did not cover its planned records")
    check_cursor(opts["head"], step, spec["head_epoch"])
    check_cursor(opts["encoder"], encoder_updates(step, spec), spec.get("encoder_epoch", 0))
    seconds = time.monotonic() - started
    result = dict(train_seconds=seconds, train_clips_per_second=seen/seconds,
                train_loss_per_clip={k: v/seen for k, v in totals.items()}, first_update=proof,
                peak_gradient_norm=peak, lr={k: opt.param_groups[0]["lr"] for k, (opt, _) in opts.items()})
    if "arm" in report:
        result["specaugment_clips"] = seen if augment else 0
    if "speed" in spec:
        result["speed_tenths"] = {str(k): v for k, v in speed_counts.items()}
    return result


def save(out, model, recipe, opts, entry, identity):
    path = out / f"PRIVATE-rnnt-{entry['step']:06}.pt"
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    state = dict(model=weights, identity=identity, interval=entry["interval"], step=entry["step"],
                 validation=entry["validation"], optimizer=opts["head"][0].state_dict(),
                 scheduler=opts["head"][1].state_dict(), encoder_optimizer=opts["encoder"][0].state_dict(),
                 encoder_scheduler=opts["encoder"][1].state_dict())
    if "expanded_epoch" in identity:
        import numpy as np
        kind, keys, position, has_gauss, cached = np.random.get_state()
        # The next interval has its own fixed seed. Preserve boundary states for inspection.
        state["rng"] = dict(python=random.getstate(), torch_cpu=torch.get_rng_state(),
                            torch_cuda=torch.cuda.get_rng_state_all(),
                            numpy=(kind, keys.tolist(), position, has_gauss, cached))
    atomic(path, lambda stream: torch.save(state, stream))
    saved = load_state(path, identity)
    strict(recipe.single(), saved["model"])
    if any(not torch.equal(v, saved["model"][k]) for k, v in weights.items()):
        raise ValueError("Saved RNN-T differs from memory")
    return dict(file=path.name, sha256=sha(path), strict_model_reload=True)


def resume(folder, out, report):
    receipts = sorted(folder.glob("progress-[0-9][0-9].json"))
    if not receipts or receipts[-1].name == "progress-00.json":
        raise ValueError("No complete interval in RESUME_DIR. Leave it empty to restart from the parent.")
    old = read(receipts[-1])
    history = old["history"]
    n = len(history) - 1
    if (not 1 <= n <= len(report["plan"]) or old["identity"] != report["identity"]
            or old["plan"] != report["plan"] or history[0] != report["history"][0]
            or old["durable_step"] != history[-1]["step"] or old.get("collapse_guard")
            or any(any(e[k] != v for k, v in p.items())
                   for e, p in zip(history[1:], report["plan"][:n], strict=True))):
        raise ValueError("Resume receipt does not match this run or requires review")
    required = [selected(report, history), history[-1]]
    if "control_boundaries" in report["policy"]:
        required.extend(e for e in history if e["step"] == report["policy"]["expansion"]["matched_step"])
    for e in required:
        if not e["interval"]:
            continue
        path = transfer.checkpoint_path(folder, e)
        if not (out / path.name).exists():
            copy_verified(path, out / path.name, e["checkpoint"]["sha256"])
    report.update(history=history, resume_attempt=old["attempt"], durable_step=old["durable_step"],
                  full_train_clips=history[-1]["cumulative_clips"], optimizer_steps=old["durable_step"])


def finish(args, recipe, report, prior, parent, sources):
    out = args.out
    best, last = selected(report, report["history"]), report["history"][-1]
    path = transfer.checkpoint_path(out if best["interval"] else parent, best)
    state = load_state(path, report["identity"] if best["interval"] else winner_identity(parent, prior, report["policy"]))
    if state["step"] != best["step"] or state["validation"] != best["validation"]:
        raise ValueError("Selected validation and checkpoint disagree")
    target = out / "PRIVATE-persian-recognizer.pt"
    coverage = {}

    def save_export(stream):
        coverage.update(export(recipe, best["checkpoint"]["sha256"], state["model"], stream,
                               scope="cv27_single_talker_rnnt_quality_open"))
    atomic(target, save_export)
    exported = load_state(target)
    strict(recipe.single(), exported["model"])
    if any(not torch.equal(v, exported["model"][k]) for k, v in state["model"].items()):
        raise ValueError("Recognizer export mismatch")
    write(out / "export-coverage.json", coverage)
    report.update(selected_step=best["step"], selected_parent=not best["interval"],
                  recognizer_export=dict(file=target.name, sha256=sha(target), tensors=len(coverage["exported"]),
                  strict_single_reload=True, strict_surt_recipient_load=coverage["strict_surt_recipient_load"],
                  coverage_sha256=sha(out / "export-coverage.json"), approved_for_multispeaker_training=False))
    report[f"improvement_vs_{report['history'][0]['step']}"] = {
        label: {k + "_reduction": report["history"][0]["validation"][k] - e["validation"][k]
                for k in ("word_errors", "character_errors")} for label, e in (("selected", best), ("last", last))}
    if "previous_best" in report:
        prior_best = report["previous_best"]
        report["word_errors_below_prior_best"] = prior_best["validation"]["word_errors"] - best["validation"]["word_errors"]
        report["best_new_step"] = min(report["history"][1:], key=word_rank)["step"]
    report["status"] = "review_required" if report["collapse_guard"] else "complete"
    write(out / REPORT, report)
    files = {f.name: f for f in (path, target, transfer.checkpoint_path(out, last), out / REPORT,
                                out / "run.json", out / "export-coverage.json",
                                out / f"progress-{last['interval']:02}.json")}
    files.update({"source/" + p.name: p for p in sources})
    files.update({"tokenizer/" + name: FA / name for name in ("bpe.model", "tokens.txt")})
    if "expansion" in report["policy"]:
        files["PRIVATE-expanded.jsonl"] = out / "PRIVATE-expanded.jsonl"
        files["validated-candidates.json"] = args.candidate_dir / "validated-candidates.json"
        for entry in report["history"][1:]:
            if entry["step"] == report["policy"]["expansion"]["matched_step"]:
                files[entry["checkpoint"]["file"]] = transfer.checkpoint_path(out, entry)
    parent_name = parent_report(report["policy"])
    if report["selected_parent"] and "winner_origin" in report["policy"]:
        origin = report["policy"]["winner_origin"]["report"]
        files["parent/" + origin] = parent / origin
    for name in (parent_name, pilot.TRAIN_MANIFEST, "freeze/validation.jsonl", "freeze/frozen.json",
                 "freeze/train.jsonl"):
        files["parent/" + name] = parent / name

    def bundle(stream):
        with tarfile.open(fileobj=stream, mode="w:gz", compresslevel=1) as archive:
            for name, file in files.items():
                archive.add(file, arcname=name, recursive=False)
    recovery = out / BUNDLE
    atomic(recovery, bundle)
    write(out / "bundle-index.json", dict(report_sha256=sha(out / REPORT), recovery_sha256=sha(recovery)))
    print(f"Status {report['status']} | selected {best['step']} | latest {last['step']} | test untouched", flush=True)
    print(f"Private recovery {recovery}", flush=True)


def run(args, report, start):
    out = args.out
    spec = read(args.policy)
    env = runtime()
    torch.cuda.reset_peak_memory_stats()
    sp, _ = persian_tokenizer()
    recipe = Recipe(args.icefall)
    parent, prior, receipt, train, lookup, validation = inputs(args, spec, env, sp)
    policy = prior.get("parent_policy", prior["policy"])
    cache_pin = spec.get("fbank", {}).get("ready_sha256")
    if cache_pin:
        if (args.cache is None or cache_pin != prior["fbank"]["ready_sha256"]
                or args.cache_sha256 != cache_pin):
            raise ValueError("Mount the reviewed epoch 4 PRIVATE-fbank folder and use its pinned digest")
    limit = spec.get("max_batch_seconds", policy["max_batch_seconds"])
    spec["encoder_start"] = prior["identity"]["ctc_step"]
    monitor_pool = train
    sources = [args.policy, Path(__file__), Path(full.__file__), Path(full.continuation.__file__),
               Path(ctc.__file__), Path(pilot.__file__), Path(transfer.__file__)]
    if "fbank" in spec:
        import rnnt_fbank
        sources.append(Path(rnnt_fbank.__file__))
    if "speed" in spec:
        import speed_review
        sources.extend(speed_review.sources(args.out))
    if "expansion" in spec:
        import expanded_train
        import speed_review
        sources.extend([Path(expanded_train.__file__), *speed_review.sources(out)])
        train, report["expansion"] = expanded_train.cohort(args, spec, train, validation, sp)
        lookup = {r["source_id"]: r for r in train}
        prior, panel = expanded_train.prepare(args, spec, prior, parent, train, validation, sources, copy_verified)
    plans, parts = schedule(train, dict(policy, max_batch_seconds=limit), spec)
    identity = dict(prior["identity"], source_hashes={p.name: sha(p) for p in sources},
                    parent_report_sha256=spec["report_sha256"], parent_checkpoint_sha256=spec["checkpoint_sha256"],
                    train_sha256=spec["full_train_sha256"])
    if args.arm:
        identity["specaugment_arm"] = report["arm"] = args.arm
    if "speed" in spec:
        identity["speed_arm"] = report["arm"] = "C"
    if "expansion" in spec:
        identity.update(expanded_epoch=args.expanded_epoch, official_train_sha256=spec["official_train_sha256"],
                        candidate_manifest_sha256=spec["expansion"]["candidate_manifest_sha256"])
    baseline = prior["history"][-1]
    first = dict(interval=0, step=spec["start_step"], cumulative_clips=0,
                 validation=baseline["validation"], checkpoint=baseline["checkpoint"])
    report.update(identity=identity, environment=env, policy=spec, parent_policy=policy, scorer=prior["scorer"],
                  data=dict(train=receipt["selected"]["train"], validation=receipt["selected"]["validation"],
                            limitations=prior["data"]["limitations"]), quality_gate=receipt["quality_gate"],
                  history=[first], plan=plans, optimizer_steps=spec["start_step"], durable_step=spec["start_step"],
                  full_train_clips=0, resume_attempt=None, collapse_guard=False, full_epoch_complete=False)
    if "expansion" in spec:
        report["data"].update(official_train=report["data"]["train"], train=report["expansion"]["combined"])
    if "best_step" in spec or "expansion" in spec:
        previous_best = baseline if "expansion" in spec else previous_winner(prior)
        report["previous_best"] = dict(interval=0, step=previous_best["step"],
                                       validation=previous_best["validation"], checkpoint=previous_best["checkpoint"])
        sizes = Counter(len(batch) for part in parts for batch in part)
        report["planned_batches"] = dict(count=sum(sizes.values()), max_batch_seconds=limit,
                                          clips_per_batch={str(k): sizes[k] for k in sorted(sizes)},
                                          mean_clips=len(train)/sum(sizes.values()))
        print(f"Batch plan | {limit}s limit | {sum(sizes.values())} updates | {len(train)/sum(sizes.values()):.2f} clips per batch",
              flush=True)
    if args.resume_dir:
        resume(args.resume_dir, out, report)
    last = report["history"][-1]
    completed = last["interval"]
    report["resumed_step"] = last["step"]
    print(f"Verified inputs | {len(train)} train | {len(validation)} validation | steps {last['step']} to {plans[-1]['step']}",
          flush=True)
    if "expansion" in spec:
        clips, frontend = expanded_train.audio(args, report, train, validation, panel)
    elif "speed" in spec:
        clips, frontend, panel = speed_review.prepare(args, report, train, validation)
    elif "fbank" in spec:
        clips, frontend = rnnt_fbank.prepare(args, train, validation, report)
    else:
        required = [lookup[c.id] for part in parts[completed:] for batch in part for c in batch] + validation
        print("Checking the clip cache and mounted archive before training", flush=True)
        clips, report["clips_restored"] = pilot.audit_clip_root(args.clips, args.archive, out, required)
        frontend = Frontend(clips)
    free = shutil.disk_usage(out).free
    print(f"Free storage after audio preparation {free/2**30:.2f} GiB", flush=True)
    if free < spec["min_free_bytes"]:
        raise OSError("Need 4 GiB after audio preparation. Use a fresh session with private mounted inputs.")
    write(out / "run.json", dict(identity=identity, environment=env, command=sys.argv,
                                 feature_options=frontend.options, clip_root=str(clips)))
    upstream = import_file("full_rnnt_optim", verify(args.icefall / STREAM / "optim.py", policy["upstream_optimizer_sha256"]))
    model = recipe.single().cuda()
    opts = optimizers(model, upstream, policy, spec)
    compute = time.monotonic()
    deadline = compute + spec["session_seconds"]

    monitor = []
    if "monitor_train_clips" in spec:
        # A fixed in-sample diagnostic, independent of sampler order and validation ranking.
        monitor = sorted(monitor_pool, key=lambda row: hashlib.sha256(
            f'{identity["seed"]}:rnnt-train-monitor:{row["source_id"]}'.encode()).digest()
        )[:spec["monitor_train_clips"]]
        if len(monitor) != spec["monitor_train_clips"] or any(r["split"] != "train" for r in monitor):
            raise ValueError("Invalid train monitor sample")
        digest = hashlib.sha256("\n".join(r["source_id"] for r in monitor).encode()).hexdigest()
        if "expansion" in spec and digest != panel[3]["train_monitor"]["sample_sha256"]:
            raise ValueError("The fixed original train monitor changed")
        report["train_monitor"] = dict(clips=len(monitor), sample_sha256=digest, by_step={})
        if completed:
            previous = read(args.resume_dir / f"progress-{completed:02}.json")["train_monitor"]
            if previous["sample_sha256"] != digest:
                raise ValueError("Train monitor changed on resume")
            report["train_monitor"]["by_step"].update(previous["by_step"])

    def evaluate(step):
        print(f"Validating step {step} on {len(validation)} held-out clips", flush=True)
        path = out / f"PRIVATE-val-{step:06}.jsonl"
        v = transfer.evaluate(model, recipe, frontend, validation, sp, deadline, path)
        print(f"Step {step} | WER {v['wer']:.2%} | CER {v['cer']:.2%} | single {v['single_token_utterances']}"
              f" | empty {v['empty_normalized_texts']} | distinct {v['distinct_normalized_outputs']}/256", flush=True)
        if monitor:
            started = time.monotonic()
            scores = transfer.evaluate(model, recipe, frontend, monitor, sp, deadline,
                                       out / f"PRIVATE-train-monitor-{step:06}.jsonl")
            report["train_monitor"]["by_step"][str(step)] = dict(
                train=scores, validation_wer=v["wer"], gap_pp=100*(v["wer"]-scores["wer"]),
                seconds=time.monotonic()-started)
            print(f"Train monitor | step {step} | {len(monitor)} clips | WER {scores['wer']:.2%}"
                  f" | validation {v['wer']:.2%}", flush=True)
        return v, full.validation_edits(path, v)

    if "previous_best" in report and report["previous_best"]["step"] != last["step"]:
        best = report["previous_best"]
        saved = load_state(transfer.checkpoint_path(parent, best), winner_identity(parent, prior, spec))
        if saved["step"] != best["step"] or saved["validation"] != best["validation"]:
            raise ValueError("Prior WER winner does not match the reviewed receipt")
        strict(model, saved["model"])
        del saved
        set_counts(model, best["step"], spec)
        measured, _ = evaluate(best["step"])
        if any(measured[k] != best["validation"][k] for k in measured if k != "mean_loss_per_utterance"):
            raise ValueError("Previous best validation did not reproduce")
        report["previous_best_reproduced"] = True
    restore(model, opts, transfer.checkpoint_path(out if completed else parent, last),
            identity if completed else prior["identity"], last, spec)
    scores, edits = evaluate(last["step"])
    drift = [k for k in scores if k != "mean_loss_per_utterance" and scores[k] != last["validation"][k]]
    if drift:
        raise ValueError(f"Validation drift before training: {drift}")
    if "baseline_transcript_sha256" in spec:
        baseline_path = f"PRIVATE-val-{spec['start_step']:06}.jsonl"
        digest = spec["baseline_transcript_sha256"]
        if completed:
            copy_verified(args.resume_dir / baseline_path, out / baseline_path, digest)
        else:
            verify(out / baseline_path, digest)
    if "previous_best" in report and report["previous_best"]["step"] == last["step"]:
        report["previous_best_reproduced"] = True
    report["resume_evidence"] = dict(step=last["step"], validation_edits=edits, mismatches=drift,
                                    head_optimizer_restored=True, encoder_optimizer_restored=bool(completed or "encoder_step_origin" in spec),
                                    optimizer_cursors={k: dict(epoch=s.epoch, batch=s.batch) for k, (_, s) in opts.items()})
    print("Baseline reproduced | both encoder and RNN-T heads are trainable", flush=True)
    if "batch_probe" in spec:
        if completed:
            report["batch_probe"] = read(args.resume_dir / f"progress-{completed:02}.json")["batch_probe"]
        else:
            report["batch_probe"] = batch_probe(recipe, model, frontend, train, lookup, report, deadline)
    write(out / f"progress-{completed:02}.json", report)
    for plan, batches in zip(plans[completed:], parts[completed:], strict=True):
        metrics = train_interval(model, opts, frontend, batches, lookup, plan, report, deadline)
        scores, edits = evaluate(plan["step"])
        entry = dict(plan, validation=scores, validation_edits=edits, **metrics)
        if shutil.disk_usage(out).free < policy["min_free_bytes"]:
            raise OSError("Insufficient checkpoint reserve. Preserve the latest completed interval.")
        entry["checkpoint"] = save(out, model, recipe, opts, entry, identity)
        report["history"].append(entry)
        threshold = spec["stop_fraction"] * scores["utterances"]
        collapse = max(scores["empty_normalized_texts"], scores["most_common_output_count"],
                       scores["utterances"] - scores["multi_token_utterances"]) >= threshold
        report.update(durable_step=plan["step"], full_train_clips=plan["cumulative_clips"], collapse_guard=collapse,
                      elapsed_seconds=time.monotonic()-start, compute_seconds=time.monotonic()-compute,
                      peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
        write(out / f"progress-{plan['interval']:02}.json", report)
        print(f"Strict reload OK | durable step {plan['step']} | {plan['cumulative_clips']}/{len(train)} clips", flush=True)
        if collapse:
            print("Output collapse guard triggered. Stop for review.", flush=True)
            break
    report.update(full_epoch_complete=report["full_train_clips"] == len(train),
                  elapsed_seconds=time.monotonic()-start, compute_seconds=time.monotonic()-compute,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    print("Exporting the selected recognizer and packing private recovery", flush=True)
    finish(args, recipe, report, prior, parent, sources)
    if "speed" in spec and report["status"] == "complete":
        speed_review.compare(out, report, model, recipe, frontend, sp, panel, deadline)
    if "expansion" in spec and report["status"] == "complete":
        expanded_train.review(out, report, model, recipe, frontend, sp, panel, deadline, set_counts, start)


def main():
    global REPORT, BUNDLE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--cache-sha256")
    for name in ("rnnt", "train", "archive", "clips", "icefall", "out", "policy", "resume-dir"):
        parser.add_argument("--" + name, type=Path, required=name not in ("train", "resume-dir", "archive"))
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--arm", choices=("A", "B"))
    parser.add_argument("--dev-dir", type=Path)
    parser.add_argument("--candidate-dir", type=Path)
    parser.add_argument("--previous-dir", type=Path)
    parser.add_argument("--expanded-epoch", type=int)
    args = parser.parse_args()
    if not args.authorized or not Path("/kaggle/input").is_dir():
        parser.error("Use the authorized private Kaggle cell only")
    spec = read(args.policy)
    if "speed" in spec and (not args.dev_dir or args.cache or args.arm or "fbank" in spec):
        parser.error("Speed training requires the raw archive and the saved development directory")
    if ("specaugment_ab" in spec) != bool(args.arm):
        parser.error("Use --arm A or B only with a paired SpecAugment policy")
    if not spec.get("fbank", {}).get("ready_sha256") and args.archive is None:
        parser.error("--archive is required without a pinned feature cache")
    epoch = spec.get("encoder_epoch", 0) + 1
    if epoch > 1:
        REPORT, BUNDLE = f"rnnt-epoch{epoch}.json", f"PRIVATE-rnnt-epoch{epoch}-recovery.tar.gz"
    if "expansion" in spec:
        import expanded_train
        if (not args.dev_dir or not args.candidate_dir or not args.expanded_epoch or args.expanded_epoch < 1
                or bool(args.previous_dir) != (args.expanded_epoch > 1) or args.cache or args.arm or "speed" in spec):
            parser.error("Expected expanded inputs and exactly one preceding run after the first pass")
        REPORT, BUNDLE = expanded_train.REPORT, expanded_train.BUNDLE
    report = dict(scope="cv27_single_talker_rnnt_full_train", attempt=args.out.name, test_scored=False,
                  status="running", quality_gate="OPEN")
    start = time.monotonic()
    try:
        run(args, report, start)
    except Exception as exc:
        traceback.print_exc()
        report.update(status="incomplete", failure_type=type(exc).__name__, elapsed_seconds=time.monotonic()-start)
        write(args.out / ("bundle-failure.json" if (args.out / REPORT).exists() else REPORT), report)
        print(f"Stopped after step {report.get('optimizer_steps', 'unknown')} | {exc}", flush=True)
        return 2
    finally:
        print(f"Share only the aggregate report: {args.out / REPORT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
