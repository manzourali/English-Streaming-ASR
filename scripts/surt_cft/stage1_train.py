"""Resumable single-speaker CFT using the pinned Icefall RNN-T loss."""

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import time
import uuid

import k2
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from baseline import Frontend, environment, load_tokenizers, prediction, subgroups
from baseline_data import canonical_hash, hash_file, read, read_rows, require, write
from cft_baseline import Recipe, STREAM, bit_equal, import_file, recognizer_state, strict_load
from cft_metrics import score
from stage1_data import SAMPLE_RATE, category, safe_relative, stage_policy, verify_plan, LEGACY_S1_PLANNER
from stage1_pcm import mounted_entries, stage_block

GIB = 1024**3


def load_parent(root, policy, key):
    spec = policy[key]
    path = root / "parents" / spec["file"]
    require(hash_file(path) == spec["sha256"], f"Pinned {key} checkpoint differs")
    value = torch.load(path, map_location="cpu", weights_only=True)
    require(value["training_updates"] == 0 and value["single_parent"] == spec["single_parent"]
            and value["vocab_size"] == spec["vocab_size"] and value["architecture"] == spec["architecture"]
            and value["tokenizer_sha256"] == spec["tokenizer_sha256"], f"Wrong {key} checkpoint provenance")
    return value["model"]


def set_counts(model, step, policy):
    for module in model.modules():
        if hasattr(module, "batch_count"):
            module.batch_count = step
    for module in model.encoder.modules():
        if hasattr(module, "batch_count"):
            module.batch_count = policy["encoder_batch_count_offset"] + step


def optimizers(model, native, policy):
    result = {}
    for key in ("encoder", "head"):
        group = [(name, param) for name, param in model.named_parameters() if name.startswith("encoder.") == (key == "encoder")]
        require(group, f"Empty optimizer group {key}")
        opt = native.ScaledAdam([p for _, p in group], lr=policy["optimizer"][key+"_lr"],
                                clipping_scale=policy["optimizer"]["clipping_scale"], parameters_names=[[name for name, _ in group]])
        scheduler = native.Eden(opt, **policy["eden"])
        scheduler.step_epoch(0)
        result[key] = (opt, scheduler)
    return result


def rng_state():
    kind, keys, position, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (kind, keys.tolist(), position, has_gauss, cached),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    kind, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


def batches_for(rows, policy, block):
    rng = random.Random(policy["seed"] + block)
    order = list(range(len(rows)))
    rng.shuffle(order)
    result = []
    for offset in range(0, len(order), policy["batch_sort_window"]):
        window = sorted(order[offset:offset+policy["batch_sort_window"]], key=lambda i: rows[i]["num_samples"])
        batch, total, longest = [], 0, 0
        for i in window:
            n = rows[i]["num_samples"]
            require(n <= policy["max_batch_seconds"] * SAMPLE_RATE, "A clip exceeds the fixed duration batch limit")
            new_longest = max(longest, n)
            if batch and (total+n > policy["max_batch_seconds"]*SAMPLE_RATE
                          or new_longest*(len(batch)+1) > policy["max_padded_seconds"]*SAMPLE_RATE
                          or len(batch) == policy["max_batch_clips"]):
                result.append(batch)
                batch, total, longest = [], 0, 0
            batch.append(i)
            total += n
            longest = max(longest, n)
        if batch:
            result.append(batch)
    rng.shuffle(result)
    require(sorted(i for batch in result for i in batch) == list(range(len(rows))), "Batch schedule lost or repeated Train rows")
    return result


def label_ids(tokenizer, row, vocabulary):
    ids = tokenizer.encode(row["text_normalized"], language=row["language"], out_type=int)
    require(ids and all(2 <= i < vocabulary for i in ids), "Invalid training target IDs")
    return ids


def augment(x, lengths, spec, rng):
    for feature, n in zip(x, lengths, strict=True):
        valid = feature[:n]
        mean = valid.mean()
        cap = min(spec["max_frames_per_mask"], int(n*spec["max_fraction_per_mask"]))
        for _ in range(spec["time_masks"]):
            width = rng.randint(0, cap)
            if width:
                start = rng.randint(0, n-width)
                valid[start:start+width] = mean
        for _ in range(spec["frequency_masks"]):
            width = rng.randint(1, spec["max_frequency_bins"])
            start = rng.randint(0, 80-width)
            valid[:, start:start+width] = mean


def rnnt_loss(model, x, lengths, labels, step, policy):
    spec = policy["loss"]
    simple, pruned = model(x=x, x_lens=lengths, y=k2.RaggedTensor(labels).to(x.device),
                           prune_range=spec["prune_range"], am_scale=spec["am_scale"], lm_scale=spec["lm_scale"])
    fraction = min(step/spec["warmup_steps"], 1.0)
    total = (1-(1-spec["simple_scale"])*fraction)*simple + (0.1+0.9*fraction)*pruned
    values = torch.stack((simple.detach(), pruned.detach(), total.detach())).tolist()
    require(all(math.isfinite(value) for value in values), f"Nonfinite RNN-T loss at update {step}")
    return total, dict(zip(("simple", "pruned", "weighted"), values, strict=True))


def audio_command(args, action):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(args.source)
    # The audio environment has its own NumPy/SciPy/libsndfile ABI.
    if args.audio_ld_library_path:
        env["LD_LIBRARY_PATH"] = args.audio_ld_library_path
    else:
        env.pop("LD_LIBRARY_PATH", None)
    command = [str(args.audio_python), "-u", str(args.source / "stage1_data.py"), "--action", action,
               "--root", str(args.root), "--inputs", str(args.inputs), "--source", str(args.source),
               "--cache", str(args.cache), "--stage", args.stage, "--mix", json.dumps(args.mix),
               "--stage-hours", str(args.stage_hours), "--block-hours", str(args.block_hours)]
    return command, env


def prepare_missing_audio(args, numbers):
    print(f"Missing PCM cache for blocks {numbers}. Rendering these blocks locally when reached.", flush=True)
    # Cached setup skips the source locator. Reuse the frozen plan and parent in the CPU environment.
    command, env = audio_command(args, "prepare")
    command.extend(["--parent-override", args.parent_override, "--libri-override", args.libri_override,
                    "--init-override", args.init_override])
    subprocess.run(command, env=env, check=True)


def train_block(args, model, opts, tokenizer, frontend, plan, block, policy, previous_step, *, mounted):
    render_start = time.monotonic()
    if not mounted:
        print(f"Block {block['number']}: preparing PCM from frozen Train sources", flush=True)
        command, env = audio_command(args, "render")
        subprocess.run([*command, "--block", str(block["number"])], env=env, check=True)
    cache = args.cache / f"block-{block['number']:04d}"
    rendered = read(cache / "cache.json")
    require(rendered["plan_id"] == plan["plan_id"] and rendered["block_sha256"] == block["sha256"]
            and rendered["samples"] == block["samples"] and hash_file(cache / "pcm.bin") == rendered["pcm_sha256"], "PCM cache receipt differs")
    manifest = args.root / "plan" / block["file"]
    require(hash_file(manifest) == block["sha256"], "Stage block manifest changed")
    rows = read_rows(manifest)
    require(len(rows) == len(rendered["index"]) == block["clips"], "Block row count differs")
    labels = [label_ids(tokenizer, row, policy["parent"]["vocab_size"]) for row in rows]
    schedule = batches_for(rows, policy, block["number"])
    schedule_sha = canonical_hash(schedule)
    rng = random.Random(policy["seed"] + 100000 + block["number"])
    samples = np.memmap(cache / "pcm.bin", dtype="<i2", mode="r", shape=(block["samples"],))
    render_seconds = time.monotonic()-render_start
    model.train()
    totals, consumed = Counter(), Counter()
    peak_norm = Counter()
    step = previous_step
    proof = None
    train_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for number, batch in enumerate(schedule, 1):
        waveforms = []
        for index in batch:
            row, receipt = rows[index], rendered["index"][index]
            offset, n = receipt["offset"], receipt["samples"]
            require(receipt["id"] == row["id"] and n == row["num_samples"] and 0 <= offset < offset+n <= len(samples), "Incorrect PCM cache index")
            pcm = samples[offset:offset+n]
            require(hashlib.sha256(pcm.tobytes()).hexdigest() == receipt["sha256"], "Rendered train waveform differs from receipt")
            waveforms.append(torch.from_numpy(pcm.astype(np.float32)/32768))
        features = frontend.fbank(waveforms)
        lens = [f.shape[0] for f in features]
        require(all(f.ndim == 2 and f.shape[1] == 80 and f.isfinite().all().item() for f in features), "Invalid training Fbank")
        require(all(len(labels[i]) <= ((n-7)//2+1)//2 for i, n in zip(batch, lens, strict=True)), "Reference exceeds supported encoder frame capacity")
        x = pad_sequence(features, batch_first=True, padding_value=math.log(1e-10)).cuda()
        lengths = torch.tensor(lens, dtype=torch.int64, device=x.device)
        augment(x, lens, policy["specaugment"], rng)
        for opt, _ in opts.values():
            opt.zero_grad()
        step += 1
        set_counts(model, step, policy)
        loss, values = rnnt_loss(model, x, lengths, [labels[i] for i in batch], step, policy)
        loss.backward()
        norms, before = {}, {}
        new_rows_before = model.joiner.output_linear.weight[500:].detach().clone() if number == 1 else None
        for key, (opt, scheduler) in opts.items():
            params = [p for group in opt.param_groups for p in group["params"] if p.grad is not None]
            norm = torch.stack([p.grad.detach().norm() for p in params]).norm().item() if params else 0.0
            require(math.isfinite(norm) and norm > 0, f"Nonfinite or zero {key} gradient before update {step}")
            norms[key] = norm
            peak_norm[key] = max(peak_norm[key], norm)
            if number == 1:
                param = next(p for p in params if torch.count_nonzero(p.grad).item())
                before[key] = param, param.detach().clone()
            scheduler.step_batch(step)
        for opt, _ in opts.values():
            opt.step()
        if number == 1:
            changes = {key: (param.detach()-old).abs().max().item() for key, (param, old) in before.items()}
            changes["appended_joiner_rows"] = (model.joiner.output_linear.weight[500:].detach()-new_rows_before).abs().max().item()
            require(all(math.isfinite(v) and v > 0 for v in changes.values()), "First update did not change parameters in each intended group")
            proof = {"step": step, "gradient_norms": norms, "max_parameter_changes": changes, "loss_sums": values}
        totals.update(values)
        totals["clips"] += len(batch)
        for index in batch:
            consumed[category(rows[index])] += rows[index]["num_samples"]
        if number == 1 or number % 25 == 0 or number == len(schedule):
            elapsed = time.monotonic()-train_start
            fraction = number/len(schedule)
            print(f"Block {block['number']}/{len(plan['blocks'])} [{'#'*int(20*fraction):<20}] {number}/{len(schedule)} updates | global {step:,} | loss/clip {totals['weighted']/totals['clips']:.3f} | ETA {(len(schedule)-number)*elapsed/number/60:.1f} min", flush=True)
    require(dict(consumed) == block["samples_by_category"] and totals["clips"] == block["clips"] and step == previous_step+len(schedule), "Training did not process the exact planned block")
    for opt, scheduler in opts.values():
        require(scheduler.batch == step and scheduler.epoch == 0 and {v["step"] for v in opt.state.values()} == {step}, "Optimizer/scheduler cursor differs from consumed batches")
    del samples
    return {"step": step, "block": block["number"], "clips": block["clips"], "samples": block["samples"],
            "samples_by_category": dict(consumed), "batch_order_sha256": schedule_sha, "pcm_sha256": rendered["pcm_sha256"],
            "unknown_reference_tokens": sum(ids.count(2) for ids in labels), "reference_tokens": sum(len(ids) for ids in labels),
            "first_update": proof, "loss_per_clip": {key: totals[key]/totals["clips"] for key in ("simple", "pruned", "weighted")},
            "peak_gradient_norm": dict(peak_norm), "learning_rates": {k: opt.param_groups[0]["lr"] for k, (opt, _) in opts.items()},
            "pcm_origin": "mounted" if mounted else "rendered",
            "render_seconds": render_seconds, "train_seconds": time.monotonic()-train_start,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "cache_path": str(cache)}


@torch.inference_mode()
def evaluate(model, recipe, architecture, tokenizer, rows, features, private_path, *, loss_policy=None, step=0):
    model.eval()
    details, losses = [], Counter()
    start = time.monotonic()
    for index, (row, feature) in enumerate(zip(rows, features, strict=True)):
        x = feature.cuda()
        encoded, lens = recipe.encode(model, architecture, x)
        ids = recipe.full_search(model=model, encoder_out=encoded, encoder_out_lens=lens)
        ids = [[int(i) for i in branch] for branch in ids]
        texts = prediction(tokenizer, ids, tokenizer.size)
        ref, hypotheses, assigned, counts = score(row["text_normalized"], texts, row["language"])
        counts.update(emitted_tokens=sum(len(b) for b in ids), new_id_emissions=sum(i >= 500 for b in ids for i in b),
                      sos_eos_emissions=sum(b.count(1) for b in ids), unk_emissions=sum(b.count(2) for b in ids))
        if loss_policy is not None:
            # Fixed (fully-warmed) objective weights for comparable Dev loss at all updates.
            labels = [label_ids(tokenizer, row, tokenizer.size)]
            _, values = rnnt_loss(model, x, torch.tensor([x.shape[1]], device=x.device), labels,
                                  loss_policy["loss"]["warmup_steps"], loss_policy)
            losses.update(values)
        details.append({"index": index, "group": row["group"], "id": row["id"], "corpus": row["corpus"], "condition": row["condition"],
                        "prompt_seen_in_train": row["prompt_seen_in_train"], "original_sample_rate": row.get("original_sample_rate"),
                        "reference": ref, "hypotheses": hypotheses, "assigned_branch": assigned, "token_ids": ids, "counts": counts})
    groups, strata = subgroups(details)
    require(len(groups) == 4 and all(metrics["clips"] == 64 for metrics in groups.values()), "Incomplete fixed Dev results")
    write(private_path, details)
    for group, metrics in groups.items():
        print(f"Dev {architecture} step {step:,} {group}: WER {metrics['wer']:.2%} | CER {metrics['cer']:.2%}", flush=True)
    return {"groups": groups, "strata": strata, "private_predictions_sha256": hash_file(private_path), "seconds": time.monotonic()-start,
            "mean_dev_loss_per_clip": {k: v/len(rows) for k, v in losses.items()} if loss_policy is not None else None}


def compare_metrics(current, old):
    for group in current:
        require(all(current[group][field] == old[group][field] for field in ("word_errors", "character_errors", "reference_words", "reference_characters", "emitted_tokens")),
                f"Fixed Dev baseline/resume did not reproduce: {group}")


def retention(metrics, baseline, policy):
    deltas = {g: 100*(metrics[g]["wer"] - baseline[g]["wer"]) for g in ("EN-clean", "EN-noisy")}
    cer_deltas = {g: 100*(metrics[g]["cer"] - baseline[g]["cer"]) for g in deltas}
    limits = policy["retention_review_margin_pp"]
    return {"wer_delta_pp": deltas, "cer_delta_pp": cer_deltas,
            "within_proposed_margins": all(deltas[g] <= limits[g] for g in deltas), "proposed_margins_pp": limits}


def rank(entry):
    metrics = entry["validation"]["groups"]
    forgetting = entry["retention"]["wer_delta_pp"]
    excess = max(0.0, *(forgetting[g] - entry["retention"]["proposed_margins_pp"][g] for g in forgetting))
    return (not entry["retention"]["within_proposed_margins"], excess,
            (metrics["FA-clean"]["wer"]+metrics["FA-noisy"]["wer"])/2,
            (forgetting["EN-clean"]+forgetting["EN-noisy"])/2, entry["step"])


def checkpoint_identity(policy, plan, source, root):
    identity = {"stage": plan["stage"], "parent_sha256": policy["parent"]["sha256"], "plan_id": plan["plan_id"],
            "policy_sha256": hash_file(source / "stage1.json"), "data_freeze_id": policy["data_freeze_id"],
            "tokenizer_sha256": policy["parent"]["tokenizer_sha256"], "runner_sha256": hash_file(source / "stage1_train.py"),
            "source_sha256": {name: hash_file(source / name) for name in ("stage1_data.py", "baseline.py", "cft_baseline.py", "cft_metrics.py")}}

    if plan["stage"] != "S1":
        previous = root / "parents/previous-review.json"
        identity["parent_sha256"] = read(previous)["best"]["sha256"]
        identity["parent_review_sha256"] = hash_file(previous)
    elif plan["planner_sha256"] == LEGACY_S1_PLANNER:
        identity["source_sha256"]["stage1_data.py"] = LEGACY_S1_PLANNER
        identity["runner_sha256"] = "77a7b7b5fb12481cf557b4389f2f134e67e0421ca5a769cd2e9e6f59ee2edfd3"
        identity["continuation_runner_sha256"] = hash_file(source / "stage1_train.py")
    return identity


def matching_identity(saved, identity):
    # The preceding runner used the same training recipe and checkpoint layout.
    original = {k: v for k, v in identity.items() if k != "continuation_runner_sha256"}
    if saved in (identity, original):
        return True
    return saved == {**original, "runner_sha256": "abe21d0dabaa75030f9a072921b88247511bd4aee43b3ed500de3a0c5694ff23"}


def save_checkpoint(root, model, opts, recipe, policy, identity, entry):
    folder = root / "checkpoints"
    folder.mkdir(exist_ok=True)
    require(shutil.disk_usage(folder).free > (policy["reserve_gib"]+1)*GIB, "Insufficient disk to safely save a durable checkpoint")
    path = folder / f"block-{entry['block']:04d}-{uuid.uuid4().hex[:8]}.pt"
    rng = rng_state()
    weights = {k: t.detach().cpu() for k, t in model.state_dict().items()}
    state = {"identity": identity, "block": entry["block"], "step": entry["step"], "model": weights, "rng": rng,
             "optimizers": {key: opt.state_dict() for key, (opt, _) in opts.items()},
             "schedulers": {key: sched.state_dict() for key, (_, sched) in opts.items()}}
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
        temp = Path(stream.name)
        torch.save(state, stream)
    reloaded = torch.load(temp, map_location="cpu", weights_only=True)
    strict_load(recipe.factory(policy["parent"]["vocab_size"], "single"), reloaded["model"])
    require(reloaded["identity"] == identity and reloaded["step"] == entry["step"] and reloaded["block"] == entry["block"]
            and all(bit_equal(reloaded["model"][k], tensor) for k, tensor in weights.items()), "Durable checkpoint reload differs")
    for key in opts:
        require({v["step"] for v in reloaded["optimizers"][key]["state"].values()} == {entry["step"]}, "Saved optimizer cursor differs")
        scheduler = opts[key][1]
        scheduler.load_state_dict(reloaded["schedulers"][key])
        require(scheduler.batch == entry["step"] and scheduler.epoch == 0, "Saved scheduler cursor differs")
    del reloaded, state, weights
    temp.rename(path)
    restore_rng(rng)
    return {"file": str(path.relative_to(root)), "sha256": hash_file(path), "bytes": path.stat().st_size, "step": entry["step"],
            "block": entry["block"], "strict_reload": True}


def load_checkpoint(root, receipt, identity):
    path = root / safe_relative(receipt["file"])
    require(hash_file(path) == receipt["sha256"], "Durable checkpoint SHA differs")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(matching_identity(state["identity"], identity) and state["step"] == receipt["step"] and state["block"] == receipt["block"], "Durable checkpoint cursor differs")
    return state


def restore(root, model, opts, identity, progress, policy):
    saved = load_checkpoint(root, progress["latest"], identity)
    strict_load(model, saved["model"])
    for key, (opt, scheduler) in opts.items():
        opt.load_state_dict(saved["optimizers"][key])
        scheduler.load_state_dict(saved["schedulers"][key])
        require(scheduler.batch == saved["step"] and scheduler.epoch == 0 and {v["step"] for v in opt.state.values()} == {saved["step"]},
                "Restored optimizer/scheduler cursor differs")
    set_counts(model, saved["step"], policy)
    restore_rng(saved["rng"])
    print(f"Restored exact optimizer, scheduler and RNG at block {saved['block']}, update {saved['step']:,}", flush=True)
    return saved["rng"]


def commit_progress(root, cache_root, model, opts, recipe, policy, identity, progress, entry):
    prior = {item["file"] for key in ("latest", "best") if (item := progress.get(key))}
    checkpoint = save_checkpoint(root, model, opts, recipe, policy, identity, entry)
    entry["checkpoint"] = checkpoint
    progress["history"].append(entry)
    progress.update(completed_blocks=entry["block"], optimizer_steps=entry["step"], latest=checkpoint,
                    consumed_samples=sum(item["samples"] for item in progress["history"]))
    winner = min(progress["history"], key=rank)
    progress["best"] = winner["checkpoint"]
    progress["best_block"] = winner["block"]
    progress["stage_complete"] = progress["completed_blocks"] == progress["planned_blocks"]
    write(root / "stage1-progress.json", progress)
    keep = {progress["latest"]["file"], progress["best"]["file"]}
    # Retire only the now-unreferenced rolling checkpoint copies from this run;
    # all block receipts, predecessor outputs and the current best/latest remain.
    for name in prior - keep:
        path = root / safe_relative(name)
        require(path.parent == root / "checkpoints", "Unexpected rolling checkpoint path")
        path.unlink(missing_ok=True)
    print(f"Durable block {entry['block']} | update {entry['step']:,} | best block {winner['block']}", flush=True)
    cache = Path(entry["cache_path"])
    # The PCM block is a temporary cache, reproducible from the immutable plan.
    require(cache.parent == cache_root and cache.name == f"block-{entry['block']:04d}", "Unexpected training cache layout")
    if cache.is_dir():
        shutil.rmtree(cache)


def train(args, recipe, policy, base, plan, identity, tokenizer, rows, features):
    root = args.root
    init = read(root / "stage1-init-review.json")
    require(hash_file(root / "stage1-init-review.json") == policy["init_review_sha256"], "Initialization report changed")
    native_path = args.icefall / STREAM / "optim.py"
    require(hash_file(native_path) == policy["optimizer"]["source_sha256"], "Native ScaledAdam/Eden source hash differs")
    native = import_file("cft_stage1_optimizer", native_path)
    model = strict_load(recipe.factory(tokenizer.size, "single"), load_parent(root, policy, "parent")).cuda()
    opts = optimizers(model, native, policy)
    baseline = init["single"]["S0"]["groups"]
    frontend = Frontend()
    progress_path = root / "stage1-progress.json"
    if progress_path.is_file():
        progress = read(progress_path)
        require(matching_identity(progress["identity"], identity) and progress["plan_id"] == plan["plan_id"]
                and progress["completed_blocks"] == len(progress["history"]), "Saved training progress differs")
        progress["identity"] = identity
        restored_rng = restore(root, model, opts, identity, progress, policy)
        measured = evaluate(model, recipe, "single", tokenizer, rows, features, root / f"PRIVATE-resume-{uuid.uuid4().hex[:8]}.json",
                            loss_policy=policy, step=progress["optimizer_steps"])
        compare_metrics(measured["groups"], progress["history"][-1]["validation"]["groups"])
        restore_rng(restored_rng)
        progress.setdefault("resume_checks", []).append({"step": progress["optimizer_steps"], "validation_exact_counts": True})
    else:
        start_step = 0
        reference = init["single"]["S0+"]["groups"]
        if plan["stage"] != "S1":
            prior = read(root / "parents/previous-review.json")
            parent = {**prior["best"], "file": "parents/previous-selected.pt"}
            restored_rng = restore(root, model, opts, prior["identity"], {"latest": parent}, policy)
            start_step = parent["step"]
            reference = prior["best_validation"]["groups"]
        measured = evaluate(model, recipe, "single", tokenizer, rows, features,
                            root / f"PRIVATE-stage-start-{uuid.uuid4().hex[:8]}.json",
                            loss_policy=policy, step=start_step)
        compare_metrics(measured["groups"], reference)
        if start_step:
            restore_rng(restored_rng)
        print(f"{plan['stage']} | parent Dev reproduced | initial update {start_step:,}", flush=True)
        progress = {"identity": identity, "init_review_sha256": policy["init_review_sha256"], "plan_id": plan["plan_id"],
                    "planned_blocks": len(plan["blocks"]), "completed_blocks": 0, "optimizer_steps": start_step, "initial_optimizer_step": start_step, "consumed_samples": 0,
                    "step_zero": measured, "history": [], "best": None, "latest": None, "stage_complete": False, "test_scored": False}
    session_start = time.monotonic()
    completed = progress["completed_blocks"]
    selected = plan["blocks"][completed:completed+args.blocks_this_run]
    require(selected, "Stage complete. Run section 6 to review the saved checkpoints.")
    entries = {}
    if args.use_pcm_cache:
        numbers = [block["number"] for block in selected]
        entries = mounted_entries(args, plan, numbers, allow_missing=True)
        missing = [n for n in numbers if n not in entries]
        print(f"Mounted PCM coverage: {len(entries)}/{len(numbers)} requested blocks", flush=True)
        if missing:
            prepare_missing_audio(args, missing)
    for block in selected:
        elapsed = time.monotonic()-session_start
        previous = progress["history"][-1] if progress["history"] else None
        next_estimate = (previous["render_seconds"]+previous["train_seconds"]+previous["validation"]["seconds"]+60) if previous else 0
        if elapsed+next_estimate >= args.session_hours*3600:
            print("Session budget reached at a durable block boundary", flush=True)
            break
        mounted = block["number"] in entries
        if mounted:
            stage_block(args, policy, plan, block["number"], entries)
        entry = train_block(args, model, opts, tokenizer, frontend, plan, block, policy,
                            progress["optimizer_steps"], mounted=mounted)
        entry["validation"] = evaluate(model, recipe, "single", tokenizer, rows, features,
                                       root / f"PRIVATE-dev-block-{block['number']:04d}-{uuid.uuid4().hex[:8]}.json",
                                       loss_policy=policy, step=entry["step"])
        entry["retention"] = retention(entry["validation"]["groups"], baseline, policy)
        commit_progress(root, args.cache, model, opts, recipe, policy, identity, progress, entry)
        actual_hours = progress["consumed_samples"]/SAMPLE_RATE/3600
        print(f"Stage {plan['stage']}: {actual_hours:.2f}/{plan['stage_hours']:.2f} audio hours | proposed English retention margin: {entry['retention']['within_proposed_margins']}", flush=True)
    require(progress["completed_blocks"] > 0, "No committed training block; increase session budget or inspect training log")


def report_stage(args, recipe, policy, plan, identity, tokenizer, rows, features):
    root = args.root
    progress = read(root / "stage1-progress.json")
    require(progress["identity"] == identity and progress["completed_blocks"] == len(progress["history"]), "Progress identity differs")
    init = read(root / "stage1-init-review.json")
    baseline_full = {r["group"]: r["official_full_A0"] for r in init["table"]}
    bridge = load_parent(root, policy, "bridge")
    bridge_reports = {}
    for key in ("latest", "best"):
        entry = progress[key]
        if key == "best" and entry["file"] == progress["latest"]["file"]:
            bridge_reports[key] = bridge_reports["latest"]
            continue
        state = load_checkpoint(root, entry, identity)
        single = state["model"]
        require(recognizer_state(bridge).keys() == single.keys(), "Trained recognizer differs from full bridge contract")
        full = strict_load(recipe.factory(tokenizer.size, "full"), {**bridge, **single}).cuda().eval()
        measured = evaluate(full, recipe, "full", tokenizer, rows, features,
                            root / f"PRIVATE-bridge-{key}-{uuid.uuid4().hex[:8]}.json", step=entry["step"])
        bridge_reports[key] = {"step": entry["step"], "validation": measured,
                               "delta_vs_official_full": retention(measured["groups"], baseline_full, policy),
                               "delta_vs_initial_bridge": retention(measured["groups"], init["bridge"]["S0+"]["groups"], policy)}
        del full, state, single
        gc.collect()
        torch.cuda.empty_cache()
    selected = load_checkpoint(root, progress["best"], identity)
    export = root / "stage1-selected-single.pt"
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as stream:
        temp = Path(stream.name)
        torch.save({"model": selected["model"], "identity": identity, "step": selected["step"], "block": selected["block"],
                    "stage_complete": progress["stage_complete"], "vocab_size": tokenizer.size}, stream)
    saved = torch.load(temp, map_location="cpu", weights_only=True)
    strict_load(recipe.factory(tokenizer.size, "single"), saved["model"])
    require(all(bit_equal(saved["model"][k], v) for k, v in selected["model"].items()), "Selected export strict reload differs")
    os.replace(temp, export)
    counts = Counter()
    for item in progress["history"]:
        counts.update(item["samples_by_category"])
    hours = {g: n/SAMPLE_RATE/3600 for g, n in counts.items()}
    total = sum(hours.values())
    replay = None
    if plan["stage"] != "S1":
        overlap = read(root / "parents/replay.json")
        require(overlap["plan_id"] == plan["plan_id"] and overlap["parent_sha256"] == identity["parent_sha256"],
                "Replay audit belongs to another stage")
        replayed = Counter()
        for item in progress["history"]:
            replayed.update(overlap["samples_by_block"][str(item["block"])])
        replay = {"reference": "recordings used through the preceding stage's selected block",
                  "hours_by_category": {g: replayed[g] / SAMPLE_RATE / 3600 for g in hours},
                  "replayed_hours": sum(replayed.values()) / SAMPLE_RATE / 3600,
                  "new_hours": (progress["consumed_samples"] - sum(replayed.values())) / SAMPLE_RATE / 3600}
    group_hours = {"EN-clean": hours.get("EN-clean", 0), "EN-noisy": hours.get("EN-noisy-natural", 0)+hours.get("EN-noisy-synthetic", 0),
                   "FA-clean": hours.get("FA-clean", 0), "FA-noisy": hours.get("FA-noisy", 0.0)}
    winner = progress["history"][progress["best_block"]-1]
    write(root / "stage1-review.json", {"identity": identity, "stage_complete": progress["stage_complete"], "test_scored": False,
          "initial_optimizer_step": progress.get("initial_optimizer_step", 0),
          "stage_optimizer_steps": progress["optimizer_steps"] - progress.get("initial_optimizer_step", 0),
          "target_duration_shares": policy["duration_shares"],
          "previous_stage_replay": replay,
          "stage_start_retention": retention(progress["step_zero"]["groups"], init["single"]["S0"]["groups"], policy),
          "completed_blocks": progress["completed_blocks"], "planned_blocks": progress["planned_blocks"], "optimizer_steps": progress["optimizer_steps"],
          "planned_hours": plan["stage_hours"], "actual_audio_hours": total, "hours_by_category": hours,
          "hours_by_group": group_hours, "actual_duration_shares": {g: v/total for g, v in group_hours.items()}, "unique_base_hours_consumed": total,
          "repeated_base_presentations": 0, "replayed_librispeech_hours": hours.get("EN-clean", 0)+hours.get("EN-noisy-synthetic", 0),
          "latest": progress["latest"], "best": progress["best"], "best_validation": winner["validation"], "best_retention": winner["retention"],
          "latest_validation": progress["history"][-1]["validation"], "step_zero": progress["step_zero"], "full_bridge_reports": bridge_reports,
          "selection_policy": "prefer within proposed English WER margins; otherwise minimize worst margin excess; then lowest equal-weight FA WER, English delta and earliest step; review required",
          "resume_checks": progress.get("resume_checks", []), "history": progress["history"],
          "selected_export": {"file": export.name, "sha256": hash_file(export), "strict_reload": True},
          "quality_acceptance": "OPEN", "progress_sha256": hash_file(root / "stage1-progress.json")})
    print(f"Report: {root / 'stage1-review.json'} | {plan['stage']} complete: {progress['stage_complete']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("train", "report"), required=True)
    for name in ("root", "inputs", "source", "icefall", "cache", "dev-cache", "audio-python"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--audio-ld-library-path", default="")
    parser.add_argument("--blocks-this-run", type=int, default=1)
    parser.add_argument("--session-hours", type=float, default=18)
    parser.add_argument("--stage", default="S1")
    parser.add_argument("--mix", type=json.loads, default=None)
    parser.add_argument("--stage-hours", type=float, default=500)
    parser.add_argument("--block-hours", type=float, default=10)
    parser.add_argument("--use-pcm-cache", action="store_true")
    parser.add_argument("--override", default="")
    parser.add_argument("--parent-override", default="")
    parser.add_argument("--libri-override", default="")
    parser.add_argument("--init-override", default="")
    args = parser.parse_args()
    require(args.blocks_this_run > 0 and args.session_hours > 0, "Positive block and session limits required")
    policy, base = stage_policy(args.source, args.stage, args.mix), read(args.source / "baseline.json")
    require(hash_file(args.source / "baseline.json") == policy["baseline_config_sha256"], "Original baseline config differs")
    plan = verify_plan(args.root / "plan", policy, args)
    require(hash_file(args.root / "PRIVATE-dev.jsonl") == base["manifest_sha256"]["PRIVATE-dev.jsonl"], "Fixed Dev changed")
    environment(args.root, args.source, base)
    _, tokenizer = load_tokenizers(args.root, base, args.source)
    recipe = Recipe(args.icefall, base)
    identity = checkpoint_identity(policy, plan, args.source, args.root)
    rows = read_rows(args.root / "PRIVATE-dev.jsonl")
    features = Frontend().features(args.dev_cache, rows)
    if args.action == "train":
        train(args, recipe, policy, base, plan, identity, tokenizer, rows, features)
    else:
        report_stage(args, recipe, policy, plan, identity, tokenizer, rows, features)


if __name__ == "__main__":
    main()
