"""Compare the transferred blank row with a fresh row before Persian ASR training."""

import argparse
import hashlib
from pathlib import Path
import random
import time

import torch

from fit import FIT, Frontend, batch_at, epoch_steps, fingerprint, load_frozen, load_state
from fit import measure, optimizer_step, runtime, update
from phase_common import CFG, ROOT, head, read, sha, verify, write
from recognition import Recipe, SPECIALS, VOCAB, persian_tokenizer, strict
from run import certification

BLANK = SPECIALS["<blk>"]
OUTPUT_PARAMS = sorted(VOCAB - {"decoder.embedding.weight"})


def reset_blank_outputs(model, recipe, original, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        fresh = recipe.single().state_dict()

    tensors = model.state_dict()
    changes = {}
    with torch.no_grad():
        for key in OUTPUT_PARAMS:
            tensor = tensors[key]
            tensor[BLANK].copy_(fresh[key][BLANK])
            delta = (tensor[BLANK] - original[key][BLANK]).abs().max().item()
            changes[key] = dict(row=BLANK, max_absolute_change=delta)

    for name, tensor in tensors.items():
        if name in changes:
            if not (torch.equal(tensor[:BLANK], original[name][:BLANK])
                    and torch.equal(tensor[BLANK + 1:], original[name][BLANK + 1:])):
                raise ValueError(f"Reset altered a nonblank row: {name}")
        elif not torch.equal(tensor, original[name]):
            raise ValueError(f"Reset altered an unrelated parameter or buffer: {name}")
    if not any(item["max_absolute_change"] for item in changes.values()):
        raise ValueError("The blank reset produced no parameter change")
    return changes


def run_arm(name, recipe, frontend, sp, original, train, validation, policy, deadline, out):
    started = time.monotonic()
    out.mkdir()
    random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    model = recipe.single()
    strict(model, original)
    changes = reset_blank_outputs(model, recipe, original, policy["reset_seed"]) if name == "B" else {}
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=FIT["lr"], weight_decay=FIT["weight_decay"])
    # Both arms use the same RNG stream for training, independent of initialization.
    random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    torch.cuda.reset_peak_memory_stats()

    write(out / "initialization.json", dict(arm=name, changed_rows=changes))
    cursor = hashlib.sha256()
    cache, history = {}, []
    steps = policy["steps_per_arm"]
    checkpoints = set(policy["validation_steps"])
    interval = policy["progress_interval"]
    first = None
    loss_since_eval = 0.0
    utterances_since_eval = 0
    utterances_processed = 0
    for step in range(steps + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError("The paired training probe exceeded its session budget")
        if step:
            batch = batch_at(train, step - 1, cache)
            event = update(model, optimizer, frontend, batch, step, prove_update=step == 1)
            cursor.update(bytes.fromhex(event["batch_sha256"]))
            loss_since_eval += event["loss_sums"]["combined"]
            utterances_since_eval += event["utterances"]
            utterances_processed += event["utterances"]
            if step == 1:
                first = event
        if step in checkpoints:
            python_rng = random.getstate()
            with torch.random.fork_rng(devices=[0]):
                validation_result = measure(model, recipe, frontend, validation, sp,
                                            min(deadline, time.monotonic() + FIT["eval_seconds"]))
            random.setstate(python_rng)
            entry = dict(step=step, validation=validation_result, train_batch_sequence_sha256=cursor.hexdigest(),
                         mean_train_loss_since_previous_eval=(
                             loss_since_eval / utterances_since_eval if utterances_since_eval else None))
            write(out / f"validation-{step:06}.json", entry)
            history.append(entry)
            loss_since_eval, utterances_since_eval = 0.0, 0
            print(f"{name} step {step}/{steps} | empty {validation_result['empty_normalized_texts']}/"
                  f"{validation_result['utterances']} | WER {validation_result['wer']:.2%}"
                  f" | CER {validation_result['cer']:.2%}", flush=True)
        elif step % interval == 0:
            filled = 20 * step // steps
            bar = "#" * filled + "-" * (20 - filled)
            print(f"{name} [{bar}] {step / steps:.0%} | step {step}/{steps}", flush=True)

    if optimizer_step(optimizer) != steps or utterances_processed != steps * FIT["batch_clips"]:
        raise ValueError("The optimizer or batch count did not reach the paired budget")
    result = dict(arm=name, changed_rows=changes, optimizer_steps=steps, train_utterances=utterances_processed,
                  first_update=first, history=history, elapsed_seconds=time.monotonic() - started,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    write(out / "fit.json", result)
    return result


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
    if BLANK != 0:
        raise ValueError("Unexpected blank ID for the pinned Persian tokenizer")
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
    if (not 0 < steps < epoch_steps(len(train)) or len(validation) != CFG["data"]["validation_clips"]
            or policy["validation_steps"] != sorted(set(policy["validation_steps"]))
            or policy["validation_steps"][0] != 0 or policy["validation_steps"][-1] != steps):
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
                                           validation_manifest_sha256=sha(frozen / "validation.jsonl")))
    a = run_arm("A", recipe, frontend, sp, original, train, validation, policy, deadline, args.out / "A")
    b = run_arm("B", recipe, frontend, sp, original, train, validation, policy, deadline, args.out / "B")

    deltas = []
    for left, right in zip(a["history"], b["history"], strict=True):
        if left["step"] != right["step"] or left["train_batch_sequence_sha256"] != right["train_batch_sequence_sha256"]:
            raise ValueError("A and B did not use the same batch sequence")
        control, reset = left["validation"], right["validation"]
        if any(control[key] != reset[key] for key in ("utterances", "reference_words", "reference_characters")):
            raise ValueError("A and B did not score the same validation references")
        deltas.append(dict(step=left["step"], wer=reset["wer"] - control["wer"], cer=reset["cer"] - control["cer"],
                           empty_normalized_texts=reset["empty_normalized_texts"] - control["empty_normalized_texts"]))

    report = args.out / "blank-init-ab.json"
    write(report, dict(scope="blank_output_row_initialization_ab", identity=identity, same_batch_sequence=True,
                       protocol_sha256=sha(args.out / "protocol.json"), A=a, B=b, B_minus_A=deltas,
                       elapsed_seconds=time.monotonic() - started))
    print(f"Share the aggregate report: {report}", flush=True)


if __name__ == "__main__":
    main()
