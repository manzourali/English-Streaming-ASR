"""Compare fixed and warmed-up learning rates with the same Persian warm start."""

import argparse
import hashlib
from pathlib import Path
import random
import time

import torch

from fit import FIT, Frontend, batch_at, epoch_steps, fingerprint, load_frozen, load_state
from fit import measure, optimizer_step, runtime, update
from phase_common import CFG, ROOT, head, read, sha, verify, write
from recognition import Recipe, persian_tokenizer, strict
from run import certification


def learning_rate(step, warmup_steps, initial_lr, target_lr):
    if step >= warmup_steps:
        return target_lr
    # Match the requested rates exactly at optimizer steps 1 and warmup_steps.
    progress = max(0, step - 1) / (warmup_steps - 1)
    return initial_lr + progress * (target_lr - initial_lr)


def run_arm(name, recipe, frontend, sp, original, train, validation, policy, deadline, out):
    started = time.monotonic()
    out.mkdir()
    random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    model = recipe.single()
    strict(model, original)
    model.cuda()
    warmup_steps = policy["warmup_steps"] if name == "B" else 0
    initial_lr = policy["initial_lr"] if warmup_steps else policy["target_lr"]
    target_lr = policy["target_lr"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=FIT["weight_decay"])
    random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    torch.cuda.reset_peak_memory_stats()

    steps = policy["steps_per_arm"]
    checkpoints = set(policy["validation_steps"])
    interval = policy["progress_interval"]
    cursor = hashlib.sha256()
    cache, history = {}, []
    first = None
    loss_sums = dict(simple=0.0, pruned=0.0, combined=0.0)
    utterances_since_eval = 0
    utterances_processed = 0
    for step in range(steps + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError("The paired learning-rate probe exceeded its session budget")
        lr = learning_rate(step, warmup_steps, initial_lr, target_lr)
        if step:
            optimizer.param_groups[0]["lr"] = lr
            batch = batch_at(train, step - 1, cache)
            event = update(model, optimizer, frontend, batch, step, prove_update=step == 1)
            for key, value in event["loss_sums"].items():
                loss_sums[key] += value
            cursor.update(bytes.fromhex(event["batch_sha256"]))
            utterances_since_eval += len(batch)
            utterances_processed += len(batch)
            if step == 1:
                first = dict(**event, learning_rate=lr)
        if step in checkpoints:
            python_rng = random.getstate()
            with torch.random.fork_rng(devices=[0]):
                result = measure(model, recipe, frontend, validation, sp,
                                 min(deadline, time.monotonic() + FIT["eval_seconds"]))
            random.setstate(python_rng)
            entry = dict(step=step, validation=result, train_batch_sequence_sha256=cursor.hexdigest(),
                         learning_rate=optimizer.param_groups[0]["lr"],
                         mean_train_losses_since_previous_eval={
                             key: value / utterances_since_eval for key, value in loss_sums.items()
                         } if utterances_since_eval else None)
            write(out / f"validation-{step:06}.json", entry)
            history.append(entry)
            loss_sums = dict.fromkeys(loss_sums, 0.0)
            utterances_since_eval = 0
            print(f"{name} step {step}/{steps} | learning rate {lr:.3e}"
                  f" | empty {result['empty_normalized_texts']}/{result['utterances']}"
                  f" | WER {result['wer']:.2%} | CER {result['cer']:.2%}", flush=True)
        elif step % interval == 0:
            filled = 20 * step // steps
            bar = "#" * filled + "-" * (20 - filled)
            print(f"{name} [{bar}] {step / steps:.0%} | step {step}/{steps}", flush=True)

    if optimizer_step(optimizer) != steps or utterances_processed != steps * FIT["batch_clips"]:
        raise ValueError("The optimizer or batch count did not reach the paired budget")
    result = dict(arm=name, warmup_steps=warmup_steps, initial_lr=initial_lr, target_lr=target_lr,
                  optimizer_steps=steps, train_utterances=utterances_processed,
                  first_update=first, history=history, elapsed_seconds=time.monotonic() - started,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    write(out / "fit.json", result)
    return result


def compare(a, b):
    deltas = []
    for left, right in zip(a["history"], b["history"], strict=True):
        if left["step"] != right["step"] or left["train_batch_sequence_sha256"] != right["train_batch_sequence_sha256"]:
            raise ValueError("A and B did not use the same batch sequence")
        control, warmed = left["validation"], right["validation"]
        if any(control[key] != warmed[key] for key in ("utterances", "reference_words", "reference_characters")):
            raise ValueError("A and B did not score the same validation references")
        deltas.append(dict(step=left["step"], wer=warmed["wer"] - control["wer"], cer=warmed["cer"] - control["cer"],
                           empty_normalized_texts=warmed["empty_normalized_texts"] - control["empty_normalized_texts"]))
    return deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "epoch-one", "icefall", "clips", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized or not Path("/kaggle/input").is_dir():
        parser.error("The training probe requires authorization and a Kaggle session.")

    policy = read(args.policy)
    if head(ROOT) != policy["training_project_sha"]:
        raise ValueError("Use the pinned CV27 training source checkout")
    started = time.monotonic()
    deadline = started + policy["session_seconds"]
    env = runtime()
    frozen = args.epoch_one / "freeze"
    verify(frozen / "frozen.json", policy["frozen_sha256"])
    warm_start = certification(args.epoch_one / "audit", policy["warm_start_project_sha"])
    verify(warm_start, policy["warm_start_sha256"])
    train = load_frozen(frozen, "train")
    validation = load_frozen(frozen, "validation")
    steps = policy["steps_per_arm"]
    eval_steps = policy["validation_steps"]
    if (not 1 < policy["warmup_steps"] < steps < epoch_steps(len(train))
            or not 0 < policy["initial_lr"] < policy["target_lr"] == FIT["lr"]
            or len(validation) != CFG["data"]["validation_clips"]
            or not eval_steps or eval_steps != sorted(set(eval_steps))
            or eval_steps[0] != 0 or eval_steps[-1] != steps or policy["warmup_steps"] not in eval_steps):
        raise ValueError("Invalid probe budget or frozen validation manifest")
    if not args.clips.is_dir():
        raise FileNotFoundError(f"Restore the original CV27 clip cache: {args.clips}")

    recipe = Recipe(args.icefall)
    sp, _ = persian_tokenizer()
    frontend = Frontend(args.clips)
    original = load_state(warm_start)["model"]
    identity = fingerprint(frozen, head(ROOT), policy["warm_start_sha256"])
    write(args.out / "protocol.json", dict(identity=identity, environment=env, policy=policy,
                                           policy_sha256=sha(args.policy), training_seed=CFG["seed"],
                                           training=FIT, feature_options=frontend.options,
                                           train_manifest_sha256=sha(frozen / "train.jsonl"),
                                           validation_manifest_sha256=sha(frozen / "validation.jsonl"),
                                           loss_scales=dict(simple=FIT["simple_scale"], pruned=1.0)))
    a = run_arm("A", recipe, frontend, sp, original, train, validation, policy, deadline, args.out / "A")
    b = run_arm("B", recipe, frontend, sp, original, train, validation, policy, deadline, args.out / "B")
    deltas = compare(a, b)
    report = args.out / "lr-warmup-ab.json"
    write(report, dict(scope="learning_rate_warmup_ab", identity=identity, same_batch_sequence=True,
                       protocol_sha256=sha(args.out / "protocol.json"), A=a, B=b, B_minus_A=deltas,
                       elapsed_seconds=time.monotonic() - started))
    print(f"Share the aggregate report: {report}", flush=True)


if __name__ == "__main__":
    main()
