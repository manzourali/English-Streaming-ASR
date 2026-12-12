"""Fit the eight manually verified CV27 training clips from the Persian warm start."""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import logging
import math
from pathlib import Path
import random
import shutil
import sys
import time

import k2
from lhotse import CutSet
from lhotse.cut import MonoCut
from lhotse.dataset import SimpleCutSampler
from lhotse.utils import fix_random_seed
import torch
from torch.nn.utils.rnn import pad_sequence

from fit import FIT, Frontend, load_frozen, load_state, runtime
from phase_common import CFG, FA_PIN, ROOT, atomic, head, normalize_text, read, sha, verify, write, write_rows
from recognition import Recipe, STREAM, import_file, persian_tokenizer, strict
from run import certification
from streaming_asr.metrics.asr import _edit_distance


def reviewed_records(args, policy, sp):
    frozen = args.epoch_one / "freeze"
    receipt = read(verify(args.receipt, policy["listening_receipt_sha256"]))
    data = read(verify(frozen / "frozen.json", policy["frozen_sha256"]))
    if (receipt["scope"] != "train_memorization_control"
            or receipt["human_audio_reference_match"] is not True
            or receipt["frozen_sha256"] != policy["frozen_sha256"]
            or receipt["train_sha256"] != data["manifests"]["train"]
            or Path(receipt["train_manifest"]) != frozen / "train.jsonl"
            or Path(receipt["clip_root"]).resolve() != args.clips.resolve()):
        raise ValueError("Listening receipt does not match the frozen train manifest and clip cache")
    selected = receipt["selected"]
    if (len(selected) != 8 or len({item["number"] for item in selected}) != 8
            or len({item["source_id"] for item in selected}) != 8):
        raise ValueError("The listening receipt must select exactly eight distinct train clips")
    records = {row["source_id"]: row for row in load_frozen(frozen, "train")}
    examples = {}
    for item in selected:
        row = records[item["source_id"]]
        text = row["text_normalized"]
        if (row["split"] != "train" or row["exclusion"] or row["unknown"] != 0
                or row["original_sha256"] != item["original_sha256"]
                or not math.isfinite(row["duration_seconds"])
                or not 0 < row["duration_seconds"] <= policy["max_batch_seconds"]
                or not text or not row["labels"]
                or any(not 3 <= token < sp.vocab_size() for token in row["labels"])
                or sp.encode(text, out_type=int) != row["labels"] or sp.decode(row["labels"]) != text):
            raise ValueError(f"Frozen audio/reference or labels differ for reviewed item {item['number']}")
        examples[str(item["number"])] = row
    return examples, data


def cache_features(frontend, examples):
    features = {}
    for number, row in examples.items():
        x, lengths = frontend.batch([row])
        capacity = ((lengths.item() - 7) // 2 + 1) // 2
        if len(row["labels"]) > capacity:
            raise ValueError(f"The reference cannot fit in the encoder frames for item {number}")
        features[number] = x.squeeze(0)
    return features


def recipe_loss(model, x, lengths, labels, step, warm_steps):
    # Match the pinned streaming train.compute_loss and keep reduction=sum.
    simple, pruned = model(x=x, x_lens=lengths, y=labels, prune_range=FIT["prune_range"],
                           am_scale=FIT["am_scale"], lm_scale=FIT["lm_scale"])
    progress = min(step / warm_steps, 1.0)
    simple_weight = 1.0 - (1.0 - FIT["simple_scale"]) * progress
    pruned_weight = 0.1 + 0.9 * progress
    combined = simple_weight * simple + pruned_weight * pruned
    values = torch.stack((simple.detach(), pruned.detach(), combined.detach())).tolist()
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError(f"Nonfinite RNN-T loss at step {step}")
    return combined, dict(zip(("simple", "pruned", "weighted"), values, strict=True))


@torch.inference_mode()
def decode_train(model, recipe, features, examples, sp, step, out):
    model.eval()
    counts = dict(exact_matches=0, empty_texts=0, emitted_tokens=0, word_errors=0,
                  reference_words=0, character_errors=0, reference_characters=0)
    private = []
    for number, row in examples.items():
        x = features[number].unsqueeze(0)
        encoded, lengths = model.encoder(x, torch.tensor([x.shape[1]], device=x.device))
        encoded = encoded[:, :lengths.item()]
        if encoded.shape[1] == 0 or not encoded.isfinite().all().item():
            raise FloatingPointError(f"Invalid encoder output for reviewed item {number} at step {step}")
        ids = recipe.greedy(model, encoded, max_sym_per_frame=FIT["decode_max_symbols_per_frame"])
        hyp = normalize_text(sp.decode(ids))
        ref = row["text_normalized"]
        ref_words, hyp_words = ref.split(), hyp.split()
        ref_chars, hyp_chars = list("".join(ref_words)), list("".join(hyp_words))
        counts["exact_matches"] += hyp == ref
        counts["empty_texts"] += not hyp
        counts["emitted_tokens"] += len(ids)
        counts["word_errors"] += _edit_distance(ref_words, hyp_words)
        counts["reference_words"] += len(ref_words)
        counts["character_errors"] += _edit_distance(ref_chars, hyp_chars)
        counts["reference_characters"] += len(ref_chars)
        private.append(dict(number=int(number), reference=ref, hypothesis=hyp, token_ids=ids))
    write_rows(out / f"PRIVATE-transcripts-{step:06}.jsonl", private)
    return dict(**counts, wer=counts["word_errors"] / counts["reference_words"],
                cer=counts["character_errors"] / counts["reference_characters"])


def training_rank(row):
    return -row["exact_matches"], row["wer"], row["cer"], row["step"]


def save_and_reload(recipe, path, state):
    atomic(path, lambda stream: torch.save(state, stream))
    reloaded = load_state(path)
    strict(recipe.single(), reloaded["model"])
    if any(not torch.equal(value, reloaded["model"][key]) for key, value in state["model"].items()):
        raise ValueError("Reloaded parameters differ from the saved model")
    return dict(step=state["step"], sha256=sha(path), strict_model_reload=True, file=path.name)


def match_predictor_scales(fresh, reference):
    """Keep fresh directions and match the warm start's row or output-channel RMS."""
    calibrated = {}
    summary = {}
    for key, tensor in fresh.items():
        rows = tensor.flatten(start_dim=1).double()
        original = reference[key].flatten(start_dim=1).double()
        fresh_rms = rows.square().mean(dim=1, keepdim=True).sqrt()
        ref_rms = original.square().mean(dim=1, keepdim=True).sqrt()
        if not (fresh_rms > 0).all().item():
            raise ValueError(f"Fresh predictor has an all-zero row in {key}")
        aligned = (rows * (ref_rms / fresh_rms)).reshape_as(tensor).to(tensor.dtype)
        measured = aligned.flatten(start_dim=1).double().square().mean(dim=1, keepdim=True).sqrt()
        if not torch.allclose(measured, ref_rms, rtol=1e-5, atol=1e-12):
            raise ValueError(f"Calibrated predictor RMS differs from its target in {key}")
        calibrated[key] = aligned
        summary[key] = dict(rows=rows.shape[0], reference_zero_rows=(ref_rms == 0).sum().item(),
                            fresh_median_rms=fresh_rms.median().item(), target_median_rms=ref_rms.median().item(),
                            calibrated_median_rms=measured.median().item())
    return calibrated, summary


def start_model(recipe, warm_state, *, arm):
    reset_predictor = arm in {"B", "C"}
    random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    model = recipe.single()
    strict(model, warm_state)
    calibration = None
    if reset_predictor:
        # Build the same pinned Predictor with its constructor's fresh initialization.
        python_rng = random.getstate()
        try:
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(CFG["seed"])
                fresh = recipe.upstream.get_decoder_model(recipe.params)
        finally:
            random.setstate(python_rng)
        fresh_state = fresh.state_dict()
        if arm == "C":
            fresh_state, calibration = match_predictor_scales(fresh_state, model.decoder.state_dict())
        strict(model.decoder, fresh_state)

    changed = [key for key, value in model.state_dict().items() if not torch.equal(value, warm_state[key])]
    predictor = [f"decoder.{key}" for key in model.decoder.state_dict()]
    if sorted(changed) != (sorted(predictor) if reset_predictor else []):
        raise ValueError(f"Unexpected changed tensors at initialization: {changed}")
    initialization = dict(predictor_reset=reset_predictor, changed_tensors=changed,
                          all_other_tensors_match_warm_start=True)
    if calibration is not None:
        initialization["matched_predictor_rms"] = calibration
    return model.cuda(), initialization


def describe_update_failure(model, optimizer, *, step, stage, epoch, batch_size, duration,
                            loss_sums, gradient_norm, preceding_updates):
    damaged = []
    gradient_peaks = []
    norms = []
    for name, parameter in model.named_parameters():
        if not parameter.isfinite().all().item():
            damaged.append(dict(parameter=name, tensor="parameter"))
        for key, value in optimizer.state.get(parameter, {}).items():
            if isinstance(value, torch.Tensor) and not value.isfinite().all().item():
                damaged.append(dict(parameter=name, tensor=f"optimizer.{key}"))
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach()
        finite = gradient.isfinite()
        if not finite.all().item():
            damaged.append(dict(parameter=name, tensor="gradient", nan=gradient.isnan().sum().item(),
                                infinity=gradient.isinf().sum().item()))
        else:
            norms.append(torch.linalg.vector_norm(gradient, dtype=torch.float64).item())
            gradient_peaks.append(dict(parameter=name, max_absolute_value=gradient.abs().max().item()))
    norm64 = math.hypot(*norms) if norms else 0.0
    has_nonfinite_gradient = any(row["tensor"] == "gradient" for row in damaged)
    if stage == "loss":
        kind = "nonfinite_loss"
    elif has_nonfinite_gradient:
        kind = "nonfinite_gradient_values"
    elif norm64 == 0:
        kind = "zero_gradient"
    else:
        kind = "float32_norm_overflow_or_underflow"
    return dict(kind=kind, failed_step=step, completed_updates=step - 1, epoch_index=epoch,
                batch_clips=batch_size, batch_duration_seconds=duration, loss_sums=loss_sums,
                current_optimizer_lr=optimizer.param_groups[0]["lr"],
                gradient_norm_fp32=gradient_norm if gradient_norm is None or math.isfinite(gradient_norm) else None,
                gradient_norm_fp64=None if has_nonfinite_gradient or stage == "loss" else norm64,
                nonfinite_tensors=damaged,
                largest_finite_gradients=sorted(gradient_peaks, key=lambda row: -row["max_absolute_value"])[:8],
                preceding_updates=preceding_updates)


def replay_sampler(sampler, saved_step, saved_epoch):
    """Reconstruct the recorded prefix using only durations and reviewed clip numbers."""
    digest = hashlib.sha256()
    visits = Counter()
    step = 0
    for epoch in range(saved_epoch + 1):
        sampler.set_epoch(epoch)
        seen = []
        for cuts in sampler:
            numbers = [cut.id for cut in cuts]
            seen.extend(numbers)
            visits.update(numbers)
            digest.update((",".join(numbers) + "\n").encode())
            step += 1
            if step == saved_step:
                # The approved step 2000 ended mid-pass. Check the first restored
                # batch against the one this exact sampler would have emitted next.
                if epoch != saved_epoch:
                    raise ValueError("Sampler replay reached the checkpoint in a different pass")
                next_numbers = [cut.id for cut in next(sampler, [])]
                if not next_numbers:
                    raise ValueError("Expected the pinned C checkpoint to be mid-pass")
                return digest, visits, seen, next_numbers
    raise ValueError("Sampler replay did not reach the pinned C checkpoint")


def run_arm(out, recipe, upstream, warm_state, sp, examples, features, identity, policy, *, arm=None, resume=None):
    started = time.monotonic()
    deadline = started + policy["max_seconds"]
    prefix = f"{arm} " if arm else ""
    model, initialization = start_model(recipe, warm_state, arm=arm)
    optimizer = upstream.ScaledAdam(model.parameters(), lr=policy["optimizer"]["base_lr"],
                                    clipping_scale=policy["optimizer"]["clipping_scale"],
                                    parameters_names=[[name for name, _ in model.named_parameters()]])
    scheduler = upstream.Eden(optimizer, **policy["eden"])
    torch.cuda.reset_peak_memory_stats()
    cut_set = CutSet.from_cuts(MonoCut(id=number, start=0.0, duration=row["duration_seconds"], channel=0)
                               for number, row in examples.items())
    sampler = SimpleCutSampler(cut_set, max_duration=policy["max_batch_seconds"], shuffle=True,
                               drop_last=False, seed=CFG["seed"])
    visits = Counter({number: 0 for number in examples})
    batch_sizes = Counter()
    max_batch_duration = 0.0
    schedule_hash = hashlib.sha256()
    history = []
    interval_losses = Counter()
    interval_clips = 0
    first_update = None
    best_entry = best_model_state = None
    arm_identity = dict(**identity, arm=arm, initialization=initialization)
    preceding_updates = []
    start_step = start_epoch = completed_epochs = 0
    first_batch = None
    seen_prefix = []
    resume_proof = None
    if resume:
        state, baseline, parent = resume
        start_step, start_epoch = state["step"], state["epoch_index"]
        if initialization != state["identity"]["initialization"]:
            raise ValueError("Reconstructed C initialization differs from the original architecture setup")
        strict(model, state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        group_lrs = [group["lr"] for group in optimizer.param_groups]
        if ({value["step"] for value in optimizer.state.values()} != {start_step}
                or (scheduler.batch, scheduler.epoch) != (start_step, start_epoch)
                or group_lrs != [baseline["learning_rate"]] or scheduler.get_lr() != group_lrs):
            raise ValueError("Restored ScaledAdam and Eden do not match the recorded step and rate")
        schedule_hash, visits, seen_prefix, first_batch = replay_sampler(sampler, start_step, start_epoch)
        if (schedule_hash.hexdigest() != baseline["batch_order_sha256"]
                or sum(visits.values()) != baseline["train_clips_seen"]):
            raise ValueError("Reconstructed train batch prefix differs from the original run")
        sampler.load_state_dict(deepcopy(state["sampler"]))
        if sampler.epoch != start_epoch:
            raise ValueError("Restored sampler pass differs from the checkpoint")
        for module in model.modules():
            if hasattr(module, "batch_count"):
                module.batch_count = start_step
        # The old checkpoint includes Python and both Torch RNG states.
        fix_random_seed(CFG["seed"] + start_epoch)
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        completed_epochs = start_epoch
        resume_proof = dict(**parent, restored_step=start_step, restored_epoch_index=start_epoch,
                            optimizer_entries=len(optimizer.state), eden_batch=scheduler.batch,
                            eden_epoch=scheduler.epoch, learning_rate=group_lrs[0],
                            python_and_torch_rng_restored=True, numpy_seed_reconstructed=True,
                            batch_prefix_matched=True, first_resumed_batch_matched=False,
                            zipformer_batch_count=start_step)
        arm_identity["parent_checkpoint_sha256"] = parent["parent_checkpoint_sha256"]

    def measure(step, epoch):
        nonlocal best_entry, best_model_state
        python_rng = random.getstate()
        try:
            with torch.random.fork_rng(devices=[0]):
                counts = decode_train(model, recipe, features, examples, sp, step, out)
        finally:
            random.setstate(python_rng)
        entry = dict(step=step, epoch_index=epoch, learning_rate=optimizer.param_groups[0]["lr"],
                     train_clips_seen=sum(visits.values()), batch_order_sha256=schedule_hash.hexdigest(), **counts,
                     train_loss_per_clip={name: value / interval_clips for name, value in interval_losses.items()}
                     if interval_clips else None)
        history.append(entry)
        write(out / f"metrics-{step:06}.json", entry)
        if step and (best_entry is None or training_rank(entry) < training_rank(best_entry)):
            best_entry = entry
            if arm:
                best_model_state = {key: value.detach().to(device="cpu", copy=True)
                                    for key, value in model.state_dict().items()}
        print(f"{prefix}Step {step:>4}/{policy['max_steps']} | exact {counts['exact_matches']}/8"
              f" | empty {counts['empty_texts']}/8 | WER {counts['wer']:.2%} | CER {counts['cer']:.2%}"
              f" | LR {entry['learning_rate']:.3g}", flush=True)

    step, epoch = start_step, start_epoch
    reason = None
    checkpoints = set(policy["report_steps"])
    if not resume:
        scheduler.step_epoch(0)
    measure(step, epoch)
    if resume:
        metric_keys = ("exact_matches", "empty_texts", "emitted_tokens", "word_errors", "reference_words",
                       "character_errors", "reference_characters")
        if any(history[-1][key] != baseline[key] for key in metric_keys):
            raise ValueError("Greedy metrics after reloading C differ from the original step 2000")
        resume_proof["greedy_baseline_matched"] = True
        print(f"Restored ScaledAdam and Eden at step {step} | greedy baseline matches", flush=True)
    while reason is None:
        if resume and epoch == start_epoch:
            seen_this_epoch = seen_prefix.copy()
        else:
            sampler.set_epoch(epoch)
            scheduler.step_epoch(epoch)
            fix_random_seed(CFG["seed"] + epoch)
            seen_this_epoch = []
        for cuts in sampler:
            if time.monotonic() >= deadline:
                reason = "time_budget"
                break
            numbers = [cut.id for cut in cuts]
            if first_batch is not None:
                if numbers != first_batch:
                    raise ValueError("Restored sampler would repeat or skip the next C batch")
                resume_proof["first_resumed_batch_matched"] = True
                first_batch = None
            duration = sum(examples[number]["duration_seconds"] for number in numbers)
            if not numbers or duration > policy["max_batch_seconds"] + 1e-6:
                raise ValueError("Sampler exceeded the duration budget")
            step += 1
            seen_this_epoch.extend(numbers)
            visits.update(numbers)
            batch_sizes[len(numbers)] += 1
            max_batch_duration = max(max_batch_duration, duration)
            schedule_hash.update((",".join(numbers) + "\n").encode())
            batch = [features[number] for number in numbers]
            x = pad_sequence(batch, batch_first=True, padding_value=math.log(1e-10))
            lengths = torch.tensor([f.shape[0] for f in batch], device=x.device)
            labels = k2.RaggedTensor([examples[number]["labels"] for number in numbers]).to(x.device)
            model.train()
            loss_sums = norm = None
            stage = "loss"
            try:
                combined, loss_sums = recipe_loss(model, x, lengths, labels, step, policy["loss_warmup_steps"])
                stage = "gradient"
                combined.backward()
                norms = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
                norm = torch.stack(norms).norm().item() if norms else 0.0
                if not math.isfinite(norm) or norm <= 0:
                    raise FloatingPointError(f"Nonfinite or zero gradient at step {step}")
            except FloatingPointError:
                if arm is None:
                    raise
                failure = describe_update_failure(model, optimizer, step=step, stage=stage, epoch=epoch,
                                                  batch_size=len(numbers), duration=duration, loss_sums=loss_sums,
                                                  gradient_norm=norm, preceding_updates=preceding_updates)
                write(out / "numeric-failure.json", failure)
                print(f"{prefix}Stopped before update {step} | {failure['kind']}", flush=True)
                return dict(arm=arm, initialization=initialization, trained_clips=len(examples), steps=step - 1,
                            stop_reason="numeric_failure", control_passed=False, first_update=first_update,
                            numeric_failure=failure, history=history, resume=resume_proof,
                            elapsed_seconds=time.monotonic() - started)
            if step == start_step + 1:
                name, parameter = next((name, p) for name, p in model.named_parameters()
                                       if p.grad is not None and torch.count_nonzero(p.grad).item())
                before = parameter.detach().clone()
            # The pinned train loop updates the Zipformer batch count after backward.
            for module in model.modules():
                if hasattr(module, "batch_count"):
                    module.batch_count = step
            scheduler.step_batch(step)
            optimizer.step()
            optimizer.zero_grad()
            preceding_updates.append(dict(step=step, gradient_norm=norm, loss_sums=loss_sums,
                                          learning_rate=optimizer.param_groups[0]["lr"]))
            preceding_updates = preceding_updates[-8:]
            if step == start_step + 1:
                change = (parameter.detach() - before).abs().max().item()
                if not math.isfinite(change) or change <= 0:
                    raise FloatingPointError("ScaledAdam did not produce the required parameter update")
                if {value["step"] for value in optimizer.state.values()} != {step}:
                    raise ValueError("ScaledAdam did not record the first update of this run")
                first_update = dict(step=step, parameter=name, max_absolute_change=change, gradient_norm=norm,
                                    loss_sums=loss_sums, learning_rate=optimizer.param_groups[0]["lr"])

            interval_losses.update(loss_sums)
            interval_clips += len(numbers)
            if step in checkpoints:
                measure(step, epoch)
                interval_losses.clear()
                interval_clips = 0
                if arm is None and history[-1]["exact_matches"] == len(examples):
                    reason = "all_eight_exact"
            elif step % 50 == 0:
                elapsed = time.monotonic() - started
                print(f"{prefix}Training {step}/{policy['max_steps']} | elapsed {elapsed / 60:.1f} min", flush=True)
            if reason or step >= policy["max_steps"]:
                reason = reason or "step_budget"
                break
        if Counter(seen_this_epoch) == Counter(examples.keys()):
            completed_epochs += 1
        elif reason is None:
            raise ValueError("The sampler did not visit each reviewed clip once this epoch")
        if reason is None:
            epoch += 1

    if history[-1]["step"] != step:
        measure(step, epoch)
    if arm is None and step and history[-1]["exact_matches"] == len(examples):
        reason = "all_eight_exact"
    if first_update is None:
        raise RuntimeError("The time budget expired before the first optimizer update")
    if {value["step"] for value in optimizer.state.values()} != {step}:
        raise ValueError("ScaledAdam and the training loop disagree on the update count")
    torch.cuda.synchronize()
    if shutil.disk_usage(out).free < FIT["min_free_bytes"]:
        raise OSError("Working disk is below the checkpoint reserve")
    checkpoint = out / f"PRIVATE-step-{step:06}.pt"
    model_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    state = dict(step=step, epoch_index=epoch, identity=arm_identity if arm else identity, model=model_state,
                 optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), sampler=sampler.state_dict(),
                 python_rng=random.getstate(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    checkpoint_receipt = save_and_reload(recipe, checkpoint, state)
    best_checkpoint = None
    if arm:
        path = out / f"PRIVATE-best-step-{best_entry['step']:06}.pt"
        best_checkpoint = save_and_reload(recipe, path, dict(step=best_entry["step"], model=best_model_state,
                                                            identity=arm_identity, train_metrics=best_entry))
    return dict(arm=arm, initialization=initialization, trained_clips=len(examples), steps=step, stop_reason=reason,
                control_passed=best_entry["exact_matches"] == len(examples),
                completed_train_passes=completed_epochs, visits_min=min(visits.values()),
                visits_max=max(visits.values()), batch_size_histogram=dict(batch_sizes),
                max_measured_batch_seconds=max_batch_duration, batch_order_sha256=schedule_hash.hexdigest(),
                first_update=first_update, best_measured_train_result=best_entry, history=history,
                checkpoint=checkpoint_receipt, best_checkpoint=best_checkpoint, resume=resume_proof,
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), elapsed_seconds=time.monotonic() - started)


def paired_results(a, b, step_budget):
    if (a["steps"] != step_budget or b["steps"] != step_budget
            or a["batch_order_sha256"] != b["batch_order_sha256"]):
        raise ValueError("Both arms must complete the same full batch sequence")
    shared = ("step", "batch_order_sha256", "epoch_index", "learning_rate", "train_clips_seen",
              "reference_words", "reference_characters")
    deltas = []
    for left, right in zip(a["history"], b["history"], strict=True):
        if any(left[key] != right[key] for key in shared):
            raise ValueError("Batch, scheduler or reference mismatch at a paired measurement")
        deltas.append(dict(step=left["step"], exact_matches=right["exact_matches"] - left["exact_matches"],
                           empty_texts=right["empty_texts"] - left["empty_texts"],
                           word_errors=right["word_errors"] - left["word_errors"],
                           character_errors=right["character_errors"] - left["character_errors"]))
    return deltas


def reuse_control_arm(previous, inputs):
    prior = read(previous / "run.json")
    current_identity = inputs["identity"]
    prior_identity = prior["identity"]
    if (prior.get("predictor_ab") is not True
            or any(prior_identity[key] != value for key, value in current_identity.items() if key != "runner_sha256")
            or any(prior[key] != inputs[key] for key in ("policy", "seed", "sampler", "scorer", "data_augmentation"))
            or any(prior["environment"][key] != inputs["environment"][key]
                   for key in ("versions", "gpu", "precision"))):
        raise ValueError("The saved A attempt does not match the paired protocol and runtime")
    verify(previous / "icefall_eight_clip.py", prior_identity["runner_sha256"])
    path = previous / "A" / "arm.json"
    arm = read(path)
    if (arm["arm"] != "A" or arm["steps"] != inputs["policy"]["max_steps"]
            or arm["initialization"]["predictor_reset"] or arm["initialization"]["changed_tensors"]):
        raise ValueError("Expected a complete saved A arm with the original warm start")
    for key in ("checkpoint", "best_checkpoint"):
        checkpoint = arm[key]
        filename = checkpoint["file"]
        if Path(filename).name != filename or not checkpoint["strict_model_reload"]:
            raise ValueError("Invalid saved A checkpoint receipt")
        verify(path.parent / filename, checkpoint["sha256"])
    return arm, dict(attempt=previous.name, arm_report_sha256=sha(path), runner_sha256=prior_identity["runner_sha256"])


def load_c_resume(previous, inputs):
    report_path = previous / "predictor-scale-ac.json"
    report = read(report_path)
    if (report.get("status") != "complete"
            or any(report["identity"][key] != value for key, value in inputs["identity"].items()
                   if key != "runner_sha256")
            or any(report[key] != inputs[key] for key in ("policy", "seed", "sampler", "scorer", "data_augmentation"))
            or any(report["environment"][key] != inputs["environment"][key]
                   for key in ("versions", "gpu", "precision"))):
        raise ValueError("The completed C report differs from the pinned input or runtime contract")
    control = report["arms"]["C"]
    baseline = control["history"][-1]
    evidence = control["checkpoint"]
    name = "PRIVATE-step-002000.pt"
    digest = "26593d04264e4ae1b3a508c709f5fef4381a124a7a08a7402943565bf444d7c4"
    if (evidence["file"] != name or evidence["sha256"] != digest or not evidence["strict_model_reload"]
            or evidence["step"] != 2000 or baseline["step"] != 2000 or control["steps"] != 2000
            or baseline["epoch_index"] != 666 or "matched_predictor_rms" not in control["initialization"]):
        raise ValueError("Expected the complete, scale-calibrated C checkpoint at step 2000")
    state = load_state(verify(previous / "C" / name, digest))
    expected_identity = dict(**report["identity"], arm="C", initialization=control["initialization"])
    if (state["identity"] != expected_identity or state["step"] != 2000
            or state["epoch_index"] != baseline["epoch_index"]):
        raise ValueError("Serialized C state does not match the reviewed parent report")
    parent = dict(parent_attempt=previous.name, parent_report_sha256=sha(report_path), parent_checkpoint_sha256=digest)
    return state, baseline, parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("policy", "receipt", "epoch-one", "icefall", "clips", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--predictor-ab", action="store_true")
    parser.add_argument("--calibrated-predictor", action="store_true")
    parser.add_argument("--reuse-a", type=Path)
    parser.add_argument("--resume-c", type=Path)
    args = parser.parse_args()
    if (args.reuse_a is not None or args.calibrated_predictor) and not args.predictor_ab:
        parser.error("--reuse-a and --calibrated-predictor require --predictor-ab")
    if args.resume_c is not None and args.predictor_ab:
        parser.error("--resume-c is a continuation of C")
    policy = read(args.policy)
    if head(ROOT) != policy["training_project_sha"]:
        raise ValueError("Unexpected Phase 1 project checkout")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    environment = runtime()
    sp, _ = persian_tokenizer()
    examples, frozen = reviewed_records(args, policy, sp)
    warm_path = certification(args.epoch_one / "audit", policy["warm_start_project_sha"])
    verify(warm_path, policy["warm_start_sha256"])
    recipe = Recipe(args.icefall)
    streaming = args.icefall / STREAM
    optimizer_path = verify(streaming / "optim.py", policy["upstream_optimizer_sha256"])
    verify(streaming / "asr_datamodule.py", policy["upstream_datamodule_sha256"])
    upstream = import_file("cv27_reference_optim", optimizer_path)
    warm_state = load_state(warm_path)["model"]
    frontend = Frontend(args.clips)
    features = cache_features(frontend, examples)
    identity = dict(project_sha=head(ROOT), icefall_sha=CFG["icefall_revision"],
                    runner_sha256=sha(Path(__file__)), policy_sha256=sha(args.policy),
                    warm_start_sha256=policy["warm_start_sha256"],
                    frozen_sha256=policy["frozen_sha256"], train_sha256=frozen["manifests"]["train"],
                    listening_receipt_sha256=policy["listening_receipt_sha256"], tokenizer_sha256=FA_PIN["sha256"])
    inputs = dict(identity=identity, environment=environment, policy=policy, seed=CFG["seed"],
                  sampler="lhotse.SimpleCutSampler", data_augmentation=False,
                  scorer=dict(decoder="Icefall greedy", max_symbols_per_frame=FIT["decode_max_symbols_per_frame"],
                              normalization="Phase 1 Persian normalization"))
    write(args.out / "run.json", dict(**inputs, command=sys.argv, feature_options=frontend.options,
                                     predictor_ab=args.predictor_ab, calibrated_predictor=args.calibrated_predictor))
    if args.resume_c is not None:
        resume = load_c_resume(args.resume_c, inputs)
        continuation = dict(policy, max_steps=3000, report_steps=[2000, 2250, 2500, 2750, 3000])
        result = run_arm(args.out, recipe, upstream, warm_state, sp, examples, features, identity,
                         continuation, arm="C", resume=resume)
        complete = result["steps"] == continuation["max_steps"]
        report = args.out / "predictor-c-resume.json"
        write(report, dict(scope="cv27_eight_reviewed_train_clips_resume_c", **inputs, **result,
                           continuation=continuation, status="complete" if complete else "incomplete"))
        if not complete:
            print(f"Share only the aggregate report: {report}", flush=True)
            raise SystemExit(2)
    elif args.predictor_ab:
        candidate = "C" if args.calibrated_predictor else "B"
        names = ("A", candidate)
        arms = {}
        saved_a = None
        if args.reuse_a is not None:
            arms["A"], saved_a = reuse_control_arm(args.reuse_a, inputs)
            print(f"Reused A | {arms['A']['steps']} completed updates | attempt {args.reuse_a.name}", flush=True)
        for arm in names:
            if arm in arms:
                continue
            out = args.out / arm
            out.mkdir()
            result = run_arm(out, recipe, upstream, warm_state, sp, examples, features, identity, policy, arm=arm)
            write(out / "arm.json", result)
            arms[arm] = result
            if result["steps"] != policy["max_steps"]:
                break
        complete = set(arms) == set(names) and all(
            result["steps"] == policy["max_steps"] for result in arms.values())
        deltas = paired_results(arms["A"], arms[candidate], policy["max_steps"]) if complete else None
        result = dict(status="complete" if complete else "incomplete", reused_a=saved_a, arms=arms,
                      matched_batch_order=True if complete else None,
                      passing_arms=[arm for arm, row in arms.items() if row["control_passed"]] if complete else None)
        if args.calibrated_predictor:
            report = args.out / "predictor-scale-ac.json"
            write(report, dict(scope="cv27_eight_reviewed_train_clips_predictor_rms_calibration", **inputs, **result,
                               deltas_c_minus_a=deltas))
        else:
            report = args.out / "predictor-init-ab.json"
            write(report, dict(scope="cv27_eight_reviewed_train_clips_predictor_initialization_ab", **inputs, **result,
                               deltas_b_minus_a=deltas))
        if not complete:
            print(f"Share only the aggregate report: {report}", flush=True)
            raise SystemExit(2)
    else:
        result = run_arm(args.out, recipe, upstream, warm_state, sp, examples, features, identity, policy)
        report = args.out / "icefall-eight-clip.json"
        write(report, dict(scope="cv27_eight_reviewed_train_clips", **inputs, **result))
    print(f"Share only the aggregate report: {report}", flush=True)


if __name__ == "__main__":
    main()
