"""One full frozen CV27 training pass from the reviewed sixth-pass CTC checkpoint."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import shutil
import sys
import tarfile
import time
import traceback

from lhotse.utils import fix_random_seed
import torch

import ctc_control as ctc
import ctc_continue as continuation
import pilot_output_audit as pilot
from corpus import DATASET, KEYS
from fit import Frontend, load_frozen, runtime
from phase_common import CFG, FA, FA_PIN, ROOT, atomic, head, read, rows, sha, verify, write
from recognition import Recipe, STREAM, import_file, persian_tokenizer


REPORT = "ctc-full-train.json"
MANIFEST = "runs/cv27-p1-first-epoch-01/freeze/train.jsonl"


def validation_edits(path, scores):
    """Explain WER/CER from the same private greedy outputs, without another decode."""
    totals = {"word": Counter(), "character": Counter()}
    for row in rows(path):
        ref, hyp = row["reference"].split(), row["hypothesis"].split()
        for unit, a, b in (("word", ref, hyp), ("character", "".join(ref), "".join(hyp))):
            # Notebook 18 breaks ties by diagonal, deletion, insertion in that order.
            previous = [(j, 0, j, 0) for j in range(len(b) + 1)]
            for i, x in enumerate(a, 1):
                current = [(i, i, 0, 0)]
                for j, y in enumerate(b, 1):
                    cost, d, ins, s = previous[j - 1]
                    diagonal = (cost + (x != y), d, ins, s + (x != y))
                    cost, d, ins, s = previous[j]
                    deletion = (cost + 1, d + 1, ins, s)
                    cost, d, ins, s = current[-1]
                    insertion = (cost + 1, d, ins + 1, s)
                    current.append(min((diagonal, deletion, insertion), key=lambda v: v[0]))
                previous = current
            errors, d, ins, s = previous[-1]
            totals[unit].update(deletions=d, insertions=ins, substitutions=s, errors=errors,
                                reference=len(a), matches=len(a) - d - s)
    for unit, values in totals.items():
        if (values["errors"] != scores[unit + "_errors"]
                or values["reference"] != scores["reference_" + unit + "s"]):
            raise ValueError(f"Inconsistent {unit} edit alignment")
    return totals


def obtain_train(source, frozen, spec):
    """The CTC parent has the subset only. Never rebuild a split from the raw TSV."""
    target = frozen / "train.jsonl"
    if source.is_dir():
        source = source / "train.jsonl"
    if source.name.endswith(".tar.gz"):
        with tarfile.open(source, "r|gz") as archive:
            for member in archive:
                if member.name != MANIFEST:
                    continue
                if not member.isfile() or not 0 < member.size <= 128 * 2**20:
                    raise ValueError("Invalid training manifest member")
                with archive.extractfile(member) as stream:
                    atomic(target, lambda dest: shutil.copyfileobj(stream, dest))
                break
            else:
                raise ValueError(f"Expected {MANIFEST} in the original epoch-one recovery")
    else:
        verify(source, spec["full_train_sha256"])
        with source.open("rb") as stream:
            atomic(target, lambda dest: shutil.copyfileobj(stream, dest))
    verify(target, spec["full_train_sha256"])
    return load_frozen(frozen, "train")


def validate_train(train, subset, validation, receipt, sp, policy):
    lookup = {r["source_id"]: r for r in train}
    if (len(train) != policy["train_clips"] or len(lookup) != len(train)
            or receipt["archive_sha256"] != DATASET["archive_sha256"]
            or any(lookup.get(r["source_id"]) != r for r in subset)):
        raise ValueError("Full train does not match the reviewed manifest and subset")
    for key in KEYS:
        values = {r[key] for r in train}
        if (values & {r[key] for r in validation}
                or (key != "speaker_hash" and len(values) != len(train))):
            raise ValueError(f"Duplicate train records or validation overlap by {key}")
    infeasible = 0
    for r in train:
        ids = r["labels"]
        if (r["split"] != "train" or r["exclusion"] or not r["text_normalized"] or not ids
                or not 0 < r["duration_seconds"] <= policy["max_batch_seconds"]
                or ids != sp.encode(r["text_normalized"], out_type=int)
                or any(not 2 <= i < 500 for i in ids) or ids.count(2) != r["unknown"]):
            raise ValueError("Invalid duration, split or Persian BPE target in full train")
        # Estimate using the actual decoded length, resample_poly and snip_edges=False.
        # The loss also checks the actual encoder lengths on each batch.
        rate = r["source_rate"]
        samples = (r["decoded_frames"] * 16000 + rate - 1) // rate
        features = (samples + 80) // 160
        infeasible += ((features - 7) // 2 + 1) // 2 < ctc.required_frames(r)
    if infeasible:
        raise ValueError(f"{infeasible} train clips may be too short for CTC. Stopped before training, no exclusions.")
    return lookup


def plan_epoch(train, policy, spec):
    epoch = spec["completed_passes"]
    sampler = ctc.sampler_for(train, policy)
    sampler.set_epoch(epoch)
    fix_random_seed(policy["seed"] + epoch)
    batches = [list(batch) for batch in sampler]
    if Counter(c.id for b in batches for c in b) != Counter(r["source_id"] for r in train):
        raise ValueError("The sampler must cover every frozen train source exactly once")
    count = spec["validation_intervals"]
    plans, slices, offset = [], [], 0
    for i in range(count):
        begin, end = len(batches) * i // count, len(batches) * (i + 1) // count
        piece = batches[begin:end]
        digest = hashlib.sha256()
        size = 0
        for batch in piece:
            digest.update((",".join(c.id for c in batch) + "\n").encode())
            size += len(batch)
        plans.append(dict(interval=i + 1, step=spec["start_step"] + end, offset=offset,
                          train_clips=size, seed=policy["seed"] + epoch + 10000 * i,
                          batch_order_sha256=digest.hexdigest()))
        offset += size
        slices.append(piece)
    return plans, slices


def resume_history(folder, out, report):
    # Only complete, validated interval boundaries are eligible. A mid-interval
    # interruption replays that interval from its durable predecessor.
    receipts = sorted(folder.glob("progress-[0-9][0-9].json"))
    if not receipts:
        raise ValueError("No complete interval found. Leave RESUME_DIR empty to start at step 8839.")
    previous = read(receipts[-1])
    history = previous["history"]
    if (previous["identity"] != report["identity"] or previous["plan"] != report["plan"]
            or history[0] != report["history"][0] or not 1 < len(history) <= len(report["plan"]) + 1):
        raise ValueError("Mismatched full-train attempt or interval plan")
    for entry, plan in zip(history[1:], report["plan"]):
        if (any(entry[k] != plan[k] for k in ("interval", "step", "batch_order_sha256", "train_clips"))
                or entry["full_train_clips"] != plan["offset"] + plan["train_clips"]
                or not entry["checkpoint"]["strict_model_reload"]):
            raise ValueError("Invalid completed-interval receipt")
    # Keep both the last and the validation winner available over multiple restarts.
    for entry in (history[-1], min(history, key=ctc.rank)):
        if not entry["interval"]:
            continue
        path = ctc.checkpoint_path(folder, entry)
        if not (out / path.name).exists():
            with path.open("rb") as src:
                atomic(out / path.name, lambda dest: shutil.copyfileobj(src, dest))
    report.update(history=history, resume_attempt=previous["attempt"],
                  durable_step=history[-1]["step"], full_train_clips=history[-1]["full_train_clips"])


def finish(args, model, recipe, report, parent, previous, interrupted=None):
    out = args.out
    history = report["history"]
    best, last = min(history, key=ctc.rank), history[-1]
    report["selected_step"] = best["step"]
    report["validation_comparisons"] = {
        label: {k + "_reduction": history[0]["validation"][k] - entry["validation"][k]
                for k in ("word_errors", "character_errors")}
        for label, entry in (("selected_vs_pass_six", best), ("last_vs_pass_six", last))}
    if last["interval"]:
        files = {"run.json": out / "run.json", REPORT: out / REPORT,
                 "parent/ctc-continue.json": parent / continuation.REPORT,
                 pilot.TRAIN_MANIFEST: parent / pilot.TRAIN_MANIFEST,
                 "tokenizer/bpe.model": FA / "bpe.model", "tokenizer/tokens.txt": FA / "tokens.txt"}
        for path in (Path(__file__), Path(ctc.__file__), Path(continuation.__file__),
                     Path(pilot.__file__), args.policy, args.continue_policy):
            files["source/" + path.name] = path
        for name in ("frozen.json", "train.jsonl", "validation.jsonl"):
            files["freeze/" + name] = parent / "freeze" / name
        if interrupted is not None:
            import ctc_recover
            files["parent/ctc-full-train.json"] = parent / REPORT
            files["source/ctc_recover.json"] = args.recovery_policy
            files["source/ctc_recover.py"] = Path(ctc_recover.__file__)
        for entry in (best, last):
            path = ctc.checkpoint_path(out if entry["interval"] else parent, entry)
            files[path.name] = path
        selected_identity = report["identity"] if best["interval"] else previous["identity"]
        if interrupted is not None and best["step"] == interrupted["durable_step"]:
            selected_identity = interrupted["identity"]
        export = ctc.export_encoder(out, model, recipe, best, files[best["checkpoint"]["file"]],
                                    selected_identity, report["identity"])
        files[export["file"]] = out / export["file"]
        report["encoder_export"] = export
        progress = out / f"progress-{last['interval']:02}.json"
        if not progress.exists():
            write(progress, report)
        files[progress.name] = progress
    write(out / REPORT, report)
    print(f"Share only the aggregate report: {out / REPORT}", flush=True)
    if last["interval"]:
        def save(stream):
            with tarfile.open(fileobj=stream, mode="w:gz", compresslevel=1) as archive:
                for name, path in files.items():
                    archive.add(path, arcname=name, recursive=False)
        recovery = out / "PRIVATE-ctc-recovery.tar.gz"
        atomic(recovery, save)
        write(out / "bundle-index.json", dict(report_sha256=sha(out / REPORT), recovery_sha256=sha(recovery)))
        print(f"Private recovery: {recovery}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "pilot", "continue-policy", "icefall", "clips", "archive", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--train-input", type=Path)
    inputs.add_argument("--recovery-policy", type=Path)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized or not Path("/kaggle/input").is_dir():
        parser.error("Use the authorized Kaggle cell only")
    start = time.monotonic()
    base, spec = read(args.policy), read(args.continue_policy)
    if (head(ROOT) != base["training_project_sha"] or CFG["icefall_revision"] != base["icefall_sha"]
            or CFG["seed"] != base["seed"] or spec["full_epochs"] != 1):
        raise ValueError("Expected the pinned environment and one planned full pass")
    verify(Path(pilot.__file__), base["helper_sha256"])
    env = runtime()
    recipe = Recipe(args.icefall)
    sp, _ = persian_tokenizer()
    prior_policy = dict(base, passes=spec["completed_passes"])
    interrupted = None
    if args.recovery_policy:
        import ctc_recover
        parent, previous, interrupted = ctc_recover.restore(args, base, spec, env)
    else:
        spec, parent, previous = continuation.restore_inputs(args, prior_policy, env, report_name=continuation.REPORT)
    frozen = parent / "freeze"
    receipt, subset, seen, validation = ctc.load_splits(parent, frozen, previous["identity"], base, sp)
    policy = dict(prior_policy, passes=spec["completed_passes"] + 1, train_clips=spec["train_clips"],
                  session_seconds=spec["session_seconds"])
    train = load_frozen(frozen, "train") if interrupted else obtain_train(args.train_input, frozen, spec)
    lookup = validate_train(train, subset, validation, receipt, sp, policy)
    plans, slices = plan_epoch(train, policy, spec)
    identity = dict(project_sha=head(ROOT), icefall_sha=CFG["icefall_revision"], seed=CFG["seed"],
                    precision=env["precision"], versions=env["versions"], tokenizer_sha256=FA_PIN["sha256"],
                    parent_report_sha256=spec["report_sha256"], parent_checkpoint_sha256=spec["checkpoint_sha256"],
                    train_sha256=spec["full_train_sha256"], validation_sha256=receipt["manifests"]["validation"],
                    frozen_sha256=sha(frozen / "frozen.json"), archive_sha256=receipt["archive_sha256"],
                    source_hashes={p.name: sha(p) for p in (Path(__file__), Path(ctc.__file__),
                        Path(continuation.__file__), Path(pilot.__file__), args.policy, args.continue_policy)})
    baseline = {k: previous["history"][-1][k] for k in ("passes", "validation", "seen_train", "step", "lr", "checkpoint")}
    baseline.update(interval=0, full_train_clips=0)
    report = dict(scope="cv27_ctc_one_full_train_epoch", attempt=args.out.name, identity=identity, environment=env,
                  policy=policy, full_train_policy=spec, data=dict(train=receipt["selected"]["train"],
                  validation=receipt["selected"]["validation"], prior_ctc_subset=len(subset),
                  outside_prior_ctc_subset=len(train)-len(subset), limitations=previous["data"]["limitations"]),
                  quality_gate=receipt["quality_gate"], test_scored=False, scorer=previous["scorer"],
                  plan=plans, history=[baseline], status="running",
                  durable_step=baseline["step"], full_train_clips=0, full_epoch_complete=False)
    if interrupted:
        if (interrupted["plan"] != plans or interrupted["history"][0] != baseline
                or interrupted["policy"] != policy or min(interrupted["history"], key=ctc.rank) != interrupted["history"][-1]):
            raise ValueError("Regenerated epoch, baseline or ranking differs from the reviewed attempt")
        for path in (args.recovery_policy, Path(ctc_recover.__file__)):
            identity["source_hashes"][path.name] = sha(path)
        identity["recovered_checkpoint_sha256"] = interrupted["history"][-1]["checkpoint"]["sha256"]
        report.update(history=list(interrupted["history"]), resume_attempt=interrupted["attempt"],
                      durable_step=interrupted["durable_step"], full_train_clips=interrupted["full_train_clips"],
                      recovery_policy=read(args.recovery_policy))
    if args.resume_dir:
        resume_history(args.resume_dir, args.out, report)
        if interrupted and report["history"][:len(interrupted["history"])] != interrupted["history"]:
            raise ValueError("RESUME_DIR is not descended from the reviewed interval-two recovery")
    last = report["history"][-1]
    print(f"Full pass | {len(train):,} clips | {len(train)-report['full_train_clips']:,} remaining"
          f" | steps {last['step']+1:,} through {plans[-1]['step']:,}", flush=True)
    required, clip_root = train + validation, args.clips
    if interrupted:
        required = ctc_recover.remaining_audio(slices, last["interval"], lookup, seen, validation)
        clip_root = ctc_recover.clip_root(args, required)
        checkpoint_size = ctc.checkpoint_path(args.out, last).stat().st_size
        ctc_recover.check_space(args.out, policy, len(plans) - last["interval"], checkpoint_size)
    clips, restored = pilot.audit_clip_root(clip_root, args.archive, args.out, required)
    if interrupted:
        ctc_recover.check_space(args.out, policy, len(plans) - last["interval"], checkpoint_size)
    if shutil.disk_usage(args.out).free < policy["min_free_bytes"]:
        raise OSError("Need 2 GiB free after preparing clips")
    report["clips_restored"] = restored
    frontend = Frontend(clips)
    write(args.out / "run.json", dict(identity=identity, environment=env, command=sys.argv,
                                     feature_options=frontend.options, clip_root=str(clips)))
    upstream = import_file("ctc_scaled_adam", verify(args.icefall / STREAM / "optim.py",
                                                     policy["upstream_optimizer_sha256"]))
    model = ctc.AcousticControl(recipe).cuda()
    optimizer = upstream.ScaledAdam(model.parameters(), lr=policy["base_lr"], clipping_scale=policy["clipping_scale"],
                                    parameters_names=[[name for name, _ in model.named_parameters()]])
    scheduler = upstream.Eden(optimizer, **policy["eden"])
    compute = time.monotonic()
    deadline = compute + policy["session_seconds"]
    torch.cuda.reset_peak_memory_stats()
    epoch = spec["completed_passes"]
    expected = identity if last["interval"] else previous["identity"]
    if interrupted and last["step"] == interrupted["durable_step"]:
        expected = interrupted["identity"]
    step = ctc.restore_training_state(args.out if last["interval"] else parent, last,
                                      expected, model, optimizer, scheduler,
                                      passes=epoch + int(last["interval"] == len(plans)),
                                      eden_epoch=epoch if last["interval"] else epoch - 1)
    report.update(optimizer_steps=step, resumed_step=step)
    continuation.verify_resume(report, model, optimizer, scheduler, ctc.measure, frontend, validation,
                               sp, deadline, args.out)
    report["resume_evidence"]["validation_edits"] = validation_edits(
        args.out / "PRIVATE-restored-validation.jsonl", last["validation"])
    try:
        for index in range(last["interval"], len(plans)):
            if interrupted:
                ctc_recover.check_space(args.out, policy, len(plans) - index, checkpoint_size)
            plan, batches = plans[index], slices[index]
            selected = {c.id: lookup[c.id] for batch in batches for c in batch}
            metrics = ctc.train_pass(model, optimizer, scheduler, batches, selected, epoch, frontend,
                                     report, deadline, plan, interval=plan)
            i = index + 1
            entry = dict(interval=i, passes=epoch + int(i == len(plans)), step=report["optimizer_steps"],
                         full_train_clips=plan["offset"] + metrics["train_clips"], **metrics)
            for split, records in (("validation", validation), ("seen_train", seen)):
                target = args.out / f"PRIVATE-{split}-interval-{i:02}.jsonl"
                entry[split] = ctc.measure(model, frontend, records, sp, deadline, target)
            v = entry["validation"]
            entry["validation_edits"] = validation_edits(args.out / f"PRIVATE-validation-interval-{i:02}.jsonl", v)
            if shutil.disk_usage(args.out).free < policy["min_free_bytes"]:
                raise OSError("Insufficient checkpoint reserve")
            entry["checkpoint"] = ctc.checkpoint(args.out, recipe, model, optimizer, scheduler, entry, identity)
            report["history"].append(entry)
            report.update(durable_step=entry["step"], full_train_clips=entry["full_train_clips"])
            write(args.out / f"progress-{i:02}.json", report)
            print(f"Saved {i}/{len(plans)} | step {entry['step']} | validation WER {v['wer']:.2%}"
                  f" | CER {v['cer']:.2%} | exact {v['exact_matches']} | empty {v['empty_normalized_texts']}"
                  f" | distinct {v['distinct_normalized_outputs']}", flush=True)
        if report["full_train_clips"] != len(train) or report["durable_step"] != plans[-1]["step"]:
            raise ValueError("Incomplete full train coverage")
        mean_loss = sum(e["train_ctc_loss_per_clip"] * e["train_clips"] for e in report["history"][1:]) / len(train)
        report.update(status="complete", full_epoch_complete=True, train_ctc_loss_per_clip=mean_loss)
    except (TimeoutError, FloatingPointError, RuntimeError, ValueError, OSError) as exc:
        traceback.print_exc()
        report.update(status="incomplete", failure_type=type(exc).__name__)
    report.update(elapsed_seconds=time.monotonic()-start, compute_seconds=time.monotonic()-compute,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    finish(args, model, recipe, report, parent, previous, interrupted)
    if not report["full_epoch_complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
