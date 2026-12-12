"""Train the calibrated C warm start on a fixed CV27 subset and score held-out speech."""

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

import k2
from lhotse import CutSet
from lhotse.cut import MonoCut
from lhotse.dataset import SimpleCutSampler
from lhotse.utils import fix_random_seed
import torch

from corpus import KEYS, frozen_receipt
from fit import FIT, Frontend, load_frozen, load_state, measure, runtime
from phase_common import CFG, FA, FA_PIN, ROOT, atomic, head, read, sha, verify, write, write_rows
from recognition import Recipe, STREAM, import_file, persian_tokenizer, strict
from run import certification


def select_train(train, validation, limit, max_duration):
    if any(row["split"] != "train" or row["exclusion"] for row in train):
        raise ValueError("Invalid frozen train manifest")
    if any(row["split"] != "validation" or row["exclusion"] for row in validation):
        raise ValueError("Invalid frozen validation manifest")
    for key in KEYS:
        if {row[key] for row in train} & {row[key] for row in validation}:
            raise ValueError(f"Frozen train and validation overlap by {key}")
    eligible = [row for row in train if 0 < row["duration_seconds"] <= max_duration]
    ordered = sorted(eligible, key=lambda row: (
        hashlib.sha256(f'{CFG["seed"]}:calibrated-pilot:{row["source_id"]}'.encode()).digest(), row["source_id"]))
    first_by_speaker = {}
    for row in ordered:
        first_by_speaker.setdefault(row["speaker_hash"], row)
    if len(ordered) < limit or len(first_by_speaker) > limit:
        raise ValueError("The fixed subset cannot cover the duration-eligible training speakers")
    first = {row["source_id"] for row in first_by_speaker.values()}
    rest = [row for row in ordered if row["source_id"] not in first]
    chosen = list(first_by_speaker.values()) + rest[:limit - len(first)]
    if len({row["source_id"] for row in chosen}) != limit:
        raise ValueError("Duplicate source IDs in the selected train subset")
    return chosen, len(train) - len(eligible)


def evaluate(model, recipe, frontend, validation, sp, deadline):
    python_rng = random.getstate()
    try:
        with torch.random.fork_rng(devices=[0]):
            return measure(model, recipe, frontend, validation, sp, deadline)
    finally:
        random.setstate(python_rng)


def validation_rank(entry):
    result = entry["validation"]
    return result["wer"], result["cer"], result["empty_normalized_texts"], entry["step"]


def track_projection(name, activations, gradients):
    def store_gradient(gradient):
        gradients[name] = gradient.detach()

    def capture(_module, _inputs, output):
        if output.requires_grad:
            activations[name] = output.detach()
            output.register_hook(store_gradient)

    return capture


def describe_tensor(tensor):
    finite = tensor.isfinite()
    values = tensor[finite]
    return dict(shape=list(tensor.shape), nan=tensor.isnan().sum().item(), infinity=tensor.isinf().sum().item(),
                finite_min=values.min().item() if values.numel() else None,
                finite_max=values.max().item() if values.numel() else None)


def pack_recovery(out, args, frozen, history, best, last):
    files = {
        "predictor-c-pilot.json": out / "predictor-c-pilot.json",
        "PRIVATE-train-subset.jsonl": out / "PRIVATE-train-subset.jsonl",
        "run.json": out / "run.json",
        "freeze/frozen.json": frozen / "frozen.json",
        "freeze/validation.jsonl": frozen / "validation.jsonl",
        "tokenizer/bpe.model": FA / "bpe.model",
        "tokenizer/tokens.txt": FA / "tokens.txt",
        "source/calibrated_predictor_pilot.py": Path(__file__),
        "source/calibrated_predictor_pilot.json": args.policy,
        "source/icefall_eight_clip.py": args.reference_runner,
        "source/icefall_eight_clip_policy.json": args.reference_policy,
    }
    for entry in (best, last):
        if entry is not None:
            checkpoint = entry["checkpoint"]
            original = out / checkpoint["file"]
            location = original if original.is_file() else args.resume_dir / checkpoint["file"]
            files[checkpoint["file"]] = verify(location, checkpoint["sha256"])
            receipt = f"pass-{entry['passes']:02d}.json"
            files[receipt] = location.with_name(receipt)
    for entry in history[1:]:
        name = f"pass-{entry['passes']:02d}.json"
        original = out / name
        files[name] = original if original.is_file() else args.resume_dir / name

    def save(stream):
        with tarfile.open(fileobj=stream, mode="w:gz", compresslevel=1) as archive:
            for name, path in files.items():
                archive.add(path, arcname=name, recursive=False)

    atomic(out / "PRIVATE-recovery.tar.gz", save)


def restore_pass(folder, identity, model, optimizer, scheduler):
    previous = read(folder / "predictor-c-pilot.json")
    if previous["identity"] != identity:
        raise ValueError("Pilot sources, input hashes or runtime differ from the saved attempt")
    history = previous["history"]
    latest = history[-1]
    receipt = latest.get("checkpoint")
    if receipt is None or latest["passes"] <= 0 or Path(receipt["file"]).name != receipt["file"]:
        raise ValueError("Resume requires a durable completed-pass checkpoint")
    state = load_state(verify(folder / receipt["file"], receipt["sha256"]), identity)
    if (state["step"] != latest["step"] or state["completed_passes"] != latest["passes"]
            or state["validation"] != latest["validation"] or not receipt["strict_model_reload"]):
        raise ValueError("The saved checkpoint does not match the recorded completed pass")
    strict(model, state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    step = latest["step"]
    if ({entry["step"] for entry in optimizer.state.values()} != {step}
            or (scheduler.batch, scheduler.epoch) != (step, latest["passes"] - 1)):
        raise ValueError("Restored ScaledAdam and Eden cursors do not match the checkpoint")
    for module in model.modules():
        if hasattr(module, "batch_count"):
            module.batch_count = step
    # Each new pass is seeded explicitly in both the fresh and resumed loops.
    return history, dict(restored_step=step, restored_passes=latest["passes"], optimizer_entries=len(optimizer.state),
                         checkpoint_sha256=receipt["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("policy", "reference-runner", "reference-policy", "epoch-one", "icefall", "clips", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--base-lr", type=float)
    parser.add_argument("--expected-subset-sha256")
    args = parser.parse_args()
    parameters = read(args.policy)
    reference = read(verify(args.reference_policy, parameters["reference_policy_sha256"]))
    optimizer_options = dict(reference["optimizer"])
    if args.base_lr is not None:
        if not math.isfinite(args.base_lr) or args.base_lr <= 0:
            parser.error("--base-lr must be positive and finite")
        optimizer_options["base_lr"] = args.base_lr
    if head(ROOT) != reference["training_project_sha"]:
        raise ValueError("Wrong pinned project checkout")
    control = import_file("cv27_calibrated_predictor_control",
                          verify(args.reference_runner, parameters["reference_runner_sha256"]))
    environment = runtime()
    start = time.monotonic()
    deadline = start + parameters["session_seconds"]
    frozen = args.epoch_one / "freeze"
    verify(frozen / "frozen.json", reference["frozen_sha256"])
    data = frozen_receipt(frozen)
    validation = load_frozen(frozen, "validation")
    if (len(validation) != parameters["validation_clips"]
            or data["manifests"]["validation"] != parameters["validation_sha256"]):
        raise ValueError("Pilot requires the original fixed 256-clip validation")
    train, over_duration = select_train(load_frozen(frozen, "train"), validation,
                                        parameters["train_clips"], reference["max_batch_seconds"])
    subset_path = args.out / "PRIVATE-train-subset.jsonl"
    write_rows(subset_path, train)
    subset_digest = sha(subset_path)
    if args.expected_subset_sha256 is not None and subset_digest != args.expected_subset_sha256:
        raise ValueError("Selected train subset differs from the original pilot")
    rows_by_id = {row["source_id"]: row for row in train}
    cut_set = CutSet.from_cuts(MonoCut(id=key, start=0.0, duration=row["duration_seconds"], channel=0)
                               for key, row in rows_by_id.items())
    sampler = SimpleCutSampler(cut_set, max_duration=reference["max_batch_seconds"], shuffle=True,
                               drop_last=False, seed=CFG["seed"])

    sp, _ = persian_tokenizer()
    verify_warm = certification(args.epoch_one / "audit", reference["warm_start_project_sha"])
    warm_path = verify(verify_warm, reference["warm_start_sha256"])
    recipe = Recipe(args.icefall)
    streaming = args.icefall / STREAM
    upstream = import_file("cv27_pilot_scaled_adam", verify(streaming / "optim.py", reference["upstream_optimizer_sha256"]))
    verify(streaming / "asr_datamodule.py", reference["upstream_datamodule_sha256"])
    model, initialization = control.start_model(recipe, load_state(warm_path)["model"], arm="C")
    optimizer = upstream.ScaledAdam(model.parameters(), lr=optimizer_options["base_lr"],
                                    clipping_scale=optimizer_options["clipping_scale"],
                                    parameters_names=[[name for name, _ in model.named_parameters()]])
    projection_activations, projection_gradients = {}, {}
    for name in ("simple_am_proj", "simple_lm_proj"):
        getattr(model, name).register_forward_hook(track_projection(name, projection_activations, projection_gradients))
    scheduler = upstream.Eden(optimizer, **reference["eden"])
    frontend = Frontend(args.clips)
    identity = dict(project_sha=head(ROOT), icefall_sha=CFG["icefall_revision"], pilot_sha256=sha(Path(__file__)),
                    pilot_policy_sha256=sha(args.policy), control_sha256=sha(args.reference_runner),
                    control_policy_sha256=sha(args.reference_policy), warm_start_sha256=reference["warm_start_sha256"],
                    frozen_sha256=reference["frozen_sha256"], train_sha256=data["manifests"]["train"],
                    train_subset_sha256=subset_digest, validation_sha256=data["manifests"]["validation"],
                    tokenizer_sha256=FA_PIN["sha256"], seed=CFG["seed"],
                    precision=environment["precision"], versions=environment["versions"],
                    optimizer=optimizer_options)
    write(args.out / "run.json", dict(identity=identity, environment=environment, command=sys.argv,
                                     feature_options=frontend.options, initialization=initialization))
    data_summary = dict(train_clips=len(train), train_speakers=len({row["speaker_hash"] for row in train}),
                        train_hours=sum(row["duration_seconds"] for row in train) / 3600,
                        train_unknown_tokens=sum(row["unknown"] for row in train),
                        duration_ineligible_train_clips=over_duration, validation_clips=len(validation),
                        measured_split_overlap=False, quality_gate=data.get("quality_gate", data["gate"]),
                        limitations=data.get("limitations", []))
    history, resume_evidence = [], None
    if args.resume_dir:
        history, resume_evidence = restore_pass(args.resume_dir, identity, model, optimizer, scheduler)
    completed = history[-1]["passes"] if history else 0
    if completed >= parameters["passes"]:
        raise ValueError("The saved run already met the pilot pass budget")
    step = history[-1]["step"] if history else 0
    first_update = failure = None
    status = "complete"
    interval_updates = []
    torch.cuda.reset_peak_memory_stats()
    print(f"Pilot train subset: {len(train):,} clips | ScaledAdam base LR {optimizer_options['base_lr']:.5g}",
          flush=True)

    def validate():
        result = evaluate(model, recipe, frontend, validation, sp,
                          min(deadline, time.monotonic() + parameters["per_validation_seconds"]))
        print(f"Validation at step {step} | WER {result['wer']:.2%} | CER {result['cer']:.2%}"
              f" | empty {result['empty_normalized_texts']}/{len(validation)}", flush=True)
        return result

    try:
        if not history:
            scheduler.step_epoch(0)
            history.append(dict(passes=0, step=0, validation=validate(), checkpoint=None))
            write(args.out / "pass-00.json", history[0])

        for epoch in range(completed, parameters["passes"]):
            scheduler.step_epoch(epoch)
            sampler.set_epoch(epoch)
            fix_random_seed(CFG["seed"] + epoch)
            used = Counter()
            losses = Counter()
            batch_hash = hashlib.sha256()
            duration_max = 0.0
            for batch in sampler:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Pilot session budget expired during training")
                next_step = step + 1
                numbers = [cut.id for cut in batch]
                records = [rows_by_id[key] for key in numbers]
                duration = sum(row["duration_seconds"] for row in records)
                if not numbers or duration > reference["max_batch_seconds"] + 1e-6:
                    raise ValueError("Pilot batch violated the duration budget")
                model.train()
                x, lengths = frontend.batch(records)
                frames = ((lengths - 7) // 2 + 1) // 2
                if any(len(row["labels"]) > count for row, count in zip(records, frames.tolist(), strict=True)):
                    raise ValueError("A selected training target exceeds its measured encoder frame count")
                labels = k2.RaggedTensor([row["labels"] for row in records]).to(x.device)
                loss_values = norm = None
                stage = "loss"
                projection_activations.clear()
                projection_gradients.clear()
                try:
                    loss, loss_values = control.recipe_loss(model, x, lengths, labels, next_step,
                                                           reference["loss_warmup_steps"])
                    stage = "gradient"
                    loss.backward()
                    norms = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
                    norm = torch.stack(norms).norm().item() if norms else 0.0
                    if not math.isfinite(norm) or norm <= 0:
                        raise FloatingPointError("Nonfinite or zero gradient")
                except FloatingPointError:
                    failure = control.describe_update_failure(
                        model, optimizer, step=next_step, stage=stage, epoch=epoch, batch_size=len(records),
                        duration=duration, loss_sums=loss_values, gradient_norm=norm,
                        preceding_updates=interval_updates)
                    failure["batch_source_sha256"] = hashlib.sha256("\n".join(numbers).encode()).hexdigest()
                    failure["target_lengths"] = [len(row["labels"]) for row in records]
                    failure["encoder_frame_counts"] = frames.tolist()
                    failure["simple_projection_activations"] = {
                        key: describe_tensor(value) for key, value in projection_activations.items()}
                    failure["simple_projection_output_gradients"] = {
                        key: describe_tensor(value) for key, value in projection_gradients.items()}
                    raise

                if first_update is None:
                    name, parameter = next((name, p) for name, p in model.named_parameters()
                                           if p.grad is not None and torch.count_nonzero(p.grad).item())
                    before = parameter.detach().clone()
                for module in model.modules():
                    if hasattr(module, "batch_count"):
                        module.batch_count = next_step
                scheduler.step_batch(next_step)
                optimizer.step()
                optimizer.zero_grad()
                step = next_step
                used.update(numbers)
                losses.update(loss_values)
                duration_max = max(duration_max, duration)
                batch_hash.update((",".join(numbers) + "\n").encode())
                update = dict(step=step, gradient_norm=norm, loss_sums=loss_values,
                              learning_rate=optimizer.param_groups[0]["lr"])
                interval_updates.append(update)
                interval_updates = interval_updates[-8:]
                if first_update is None:
                    change = (parameter.detach() - before).abs().max().item()
                    if not math.isfinite(change) or change <= 0:
                        raise FloatingPointError("The first pilot update did not change model parameters")
                    first_update = dict(**update, parameter=name, max_absolute_change=change)
                if step % parameters["progress_updates"] == 0:
                    print(f"Pass {epoch + 1}/{parameters['passes']} | step {step}"
                          f" | {sum(used.values()):,}/{len(train):,} clips in this pass"
                          f" | elapsed {(time.monotonic() - start) / 60:.1f} min", flush=True)

            if used != Counter(rows_by_id.keys()):
                raise ValueError("The sampler did not cover the fixed train subset exactly once")
            if {value["step"] for value in optimizer.state.values()} != {step}:
                raise ValueError("ScaledAdam update count differs from the training loop")
            result = validate()
            if shutil.disk_usage(args.out).free < FIT["min_free_bytes"]:
                raise OSError("Working disk is below the checkpoint reserve")
            path = args.out / f"PRIVATE-step-{step:06}.pt"
            model_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            checkpoint = control.save_and_reload(recipe, path, dict(
                step=step, completed_passes=epoch + 1, identity=identity, validation=result, model=model_state,
                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), sampler=sampler.state_dict(),
                python_rng=random.getstate(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
            entry = dict(passes=epoch + 1, step=step, train_clips_seen=len(train), batch_order_sha256=batch_hash.hexdigest(),
                         longest_batch_seconds=duration_max, learning_rate=optimizer.param_groups[0]["lr"],
                         train_loss_per_clip={key: value / len(train) for key, value in losses.items()},
                         validation=result, checkpoint=checkpoint)
            write(args.out / f"pass-{epoch + 1:02d}.json", entry)
            history.append(entry)
    except (TimeoutError, FloatingPointError) as error:
        status = "time_budget" if isinstance(error, TimeoutError) else "numeric_failure"
        print(f"Pilot stopped | {status} | {error}", flush=True)

    trained = history[1:]
    best = min(trained, key=validation_rank, default=None)
    baseline = history[0]["validation"] if history else None
    evidence = []
    for entry in trained:
        value = entry["validation"]
        if (value["word_errors"] < min(baseline["word_errors"], value["reference_words"])
                and value["character_errors"] < baseline["character_errors"]
                and value["empty_normalized_texts"] < len(validation)):
            evidence.append(entry["step"])
    report_path = args.out / "predictor-c-pilot.json"
    write(report_path, dict(scope="cv27_calibrated_predictor_held_out_pilot", status=status,
                            identity=identity, environment=environment, data=data_summary,
                            policy=parameters, reference_optimizer=reference["optimizer"], optimizer=optimizer_options,
                            reference_eden=reference["eden"],
                            scorer="Phase 1 Persian normalization with fixed Icefall greedy, one symbol per frame",
                            history=history, selected_checkpoint=best, steps_with_held_out_learning_signal=evidence,
                            completed_passes=trained[-1]["passes"] if trained else 0, optimizer_steps=step,
                            first_update=first_update, resume=resume_evidence, numeric_failure=failure,
                            elapsed_seconds=time.monotonic() - start,
                            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
    print(f"Share only the aggregate report: {report_path}", flush=True)
    if trained:
        pack_recovery(args.out, args, frozen, history, best, trained[-1])
        print(f"Private recovery: {args.out / 'PRIVATE-recovery.tar.gz'}", flush=True)
    if status != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
