"""Bounded FP32 training, checkpoint selection and opt-in final scoring."""
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time

import k2
import kaldifeat
import torch
from torch.nn.utils.rnn import pad_sequence

from corpus import EPOCH_GATE, TECHNICAL_GATE, frozen_receipt, waveform
from phase_common import CFG, CONFIG_PATH, FA_PIN, ROOT, atomic, normalize_text, read, rows, sha, verify, write
from recognition import strict
from streaming_asr.metrics.asr import _edit_distance

FIT = CFG["training"]


def runtime():
    import ctypes
    from importlib.metadata import version
    import platform
    import sys

    if (sys.version_info[:3] != (3, 12, 10) or torch.version.cuda != "12.1"
            or not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Expected Python 3.12.10 and one CUDA 12.1 GPU")
    versions = {}
    for relative in ("configs/surt_base/requirements-kaggle.txt",
                     "configs/surt_cv27_phase1/requirements-extra.txt"):
        for line in (ROOT / relative).read_text().splitlines():
            if line and not line.startswith("#"):
                name, expected = line.split("==")
                versions[name] = version(name)
                if versions[name] != expected:
                    raise RuntimeError(f"Environment drift: {name} requires {expected}")
    ctypes.CDLL("libnvrtc.so.12")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    return dict(python=sys.version, platform=platform.platform(), gpu=torch.cuda.get_device_name(0),
                gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory, precision="float32",
                versions=versions)


class Frontend:
    def __init__(self, clips):
        self.clips = clips
        options = kaldifeat.FbankOptions()
        options.device = torch.device("cpu")
        options.frame_opts.samp_freq = 16000
        options.frame_opts.frame_length_ms = 25
        options.frame_opts.frame_shift_ms = 10
        options.frame_opts.dither = 0
        options.frame_opts.snip_edges = False
        options.mel_opts.num_bins = 80
        options.mel_opts.high_freq = -400
        self.fbank = kaldifeat.Fbank(options)
        self.options = str(options)

    def batch(self, records):
        waveforms = []
        for record in records:
            name = record["source_id"]
            if Path(name).name != name or not name.endswith(".mp3"):
                raise ValueError("Invalid frozen manifest clip path")
            path = verify(self.clips / name, record["original_sha256"])
            data, facts = waveform(path)
            if data is None or facts["waveform_sha256"] != record["waveform_sha256"]:
                raise ValueError("Decoded audio differs from the frozen manifest")
            waveforms.append(torch.from_numpy(data))
        features = self.fbank(waveforms)
        x = pad_sequence(features, batch_first=True, padding_value=math.log(1e-10)).to("cuda")
        lengths = torch.tensor([f.shape[0] for f in features], device="cuda")
        if x.shape[-1] != 80 or not torch.isfinite(x).all().item():
            raise ValueError("Invalid log-Mel features")
        return x, lengths


def losses(model, x, lengths, records):
    labels = k2.RaggedTensor([row["labels"] for row in records]).to(x.device)
    simple, pruned = model(x=x, x_lens=lengths, y=labels, prune_range=FIT["prune_range"],
                           am_scale=FIT["am_scale"], lm_scale=FIT["lm_scale"])
    combined = FIT["simple_scale"] * simple + pruned
    if not torch.stack((simple, pruned, combined)).isfinite().all().item():
        raise FloatingPointError("Nonfinite enabled RNN-T loss")
    return combined, dict(simple=simple.item(), pruned=pruned.item(), combined=combined.item())


def epoch_steps(utterances):
    return math.ceil(utterances / FIT["batch_clips"])


def batch_at(records, step, epoch_cache):
    size = FIT["batch_clips"]
    batches = epoch_steps(len(records))
    epoch, offset = divmod(step, batches)
    if epoch not in epoch_cache:
        order = list(range(len(records)))
        random.Random(CFG["seed"] + epoch).shuffle(order)
        epoch_cache.clear()
        epoch_cache[epoch] = order
    order = epoch_cache[epoch][offset * size:(offset + 1) * size]
    return [records[i] for i in order]


def update(model, optimizer, frontend, batch, step, prove_update):
    model.train()
    for module in model.modules():
        if hasattr(module, "batch_count"):
            module.batch_count = step
    optimizer.zero_grad(set_to_none=True)
    x, lengths = frontend.batch(batch)
    combined, values = losses(model, x, lengths, batch)
    (combined / len(batch)).backward()
    grads = [parameter for parameter in model.parameters() if parameter.grad is not None]
    norm = torch.nn.utils.clip_grad_norm_(grads, FIT["clip_grad_norm"], error_if_nonfinite=True).item()
    if not 0 < norm:
        raise FloatingPointError("Empty or zero gradient")
    proof = None
    if prove_update:
        name, parameter = next((name, p) for name, p in model.named_parameters()
                               if p.grad is not None and torch.count_nonzero(p.grad).item())
        before = parameter.detach().clone()
    optimizer.step()
    if prove_update:
        maximum = (parameter.detach() - before).abs().max().item()
        if not math.isfinite(maximum) or maximum <= 0:
            raise FloatingPointError("Optimizer step did not produce the required finite update")
        proof = dict(parameter=name, max_absolute_change=maximum)
    return dict(step=step, loss_sums=values, utterances=len(batch), finite_gradient_norm=norm,
                parameters_with_gradient=len(grads), parameter_update=proof,
                batch_sha256=hashlib.sha256("\n".join(row["original_sha256"] for row in batch).encode()).hexdigest())


@torch.inference_mode()
def measure(model, recipe, frontend, records, sp, deadline):
    model.eval()
    errors = dict(word_errors=0, reference_words=0, character_errors=0, reference_characters=0)
    totals = dict(simple=0.0, pruned=0.0, combined=0.0)
    reserved_emissions = 0
    empty_token_sequences = empty_normalized_texts = emitted_tokens = 0
    start = time.monotonic()
    for row in records:
        if time.monotonic() >= deadline:
            raise TimeoutError("Held-out evaluation exceeded its time budget")
        x, lengths = frontend.batch([row])
        _, values = losses(model, x, lengths, [row])
        for key in totals:
            totals[key] += values[key]
        encoded, output_lengths = model.encoder(x, lengths)
        encoded = encoded[:, :output_lengths.item()]
        if not encoded.isfinite().all().item() or encoded.shape[1] == 0:
            raise FloatingPointError("Invalid held-out encoder output")
        ids = recipe.greedy(model, encoded, max_sym_per_frame=FIT["decode_max_symbols_per_frame"])
        reserved_emissions += ids.count(1)
        hyp = normalize_text(sp.decode(ids))
        empty_token_sequences += not ids
        empty_normalized_texts += not hyp
        emitted_tokens += len(ids)
        ref = row["text_normalized"]
        errors["word_errors"] += _edit_distance(ref.split(), hyp.split())
        errors["reference_words"] += len(ref.split())
        ref_chars, hyp_chars = list("".join(ref.split())), list("".join(hyp.split()))
        errors["character_errors"] += _edit_distance(ref_chars, hyp_chars)
        errors["reference_characters"] += len(ref_chars)
    return dict(**errors, wer=errors["word_errors"] / errors["reference_words"],
                cer=errors["character_errors"] / errors["reference_characters"],
                mean_loss_per_utterance={key: total / len(records) for key, total in totals.items()},
                empty_token_sequences=empty_token_sequences, empty_normalized_texts=empty_normalized_texts,
                emitted_tokens=emitted_tokens,
                utterances=len(records), sos_eos_id_emissions=reserved_emissions,
                elapsed_seconds=time.monotonic() - start)


def load_frozen(path, split):
    receipt = frozen_receipt(path)
    if receipt["gate"] != "APPROVED" and split == "test":
        raise ValueError("The test manifest is reserved for the approved quality protocol")
    return rows(verify(path / f"{split}.jsonl", receipt["manifests"][split]))


def fingerprint(frozen, project_commit, warm_start_digest):
    return dict(project_commit=project_commit, config_sha256=sha(CONFIG_PATH),
                icefall_revision=CFG["icefall_revision"], frozen_sha256=sha(frozen / "frozen.json"),
                warm_start_sha256=warm_start_digest, tokenizer_sha256=FA_PIN["sha256"])


def load_state(path, expected=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if expected is not None and state["identity"] != expected:
        raise ValueError("Resume contract mismatch (code, config, tokenizer, corpus or warm start)")
    return state


def load_verified_checkpoint(path, expected=None):
    if not path.name.startswith("step-") or path.suffix != ".pt":
        raise ValueError(f"Expected a step checkpoint with an adjacent receipt: {path}")
    receipt = read(path.with_name(f"checkpoint-{path.stem.removeprefix('step-')}.json"))
    state = load_state(verify(path, receipt["sha256"]), expected)
    last = state["history"][-1]
    if (path.name != f'step-{state["step"]:06}.pt' or not receipt["strict_reload"]
            or any(receipt[key] != last[key] for key in ("step", "validation", "checkpoint"))
            or last["step"] != state["step"]):
        raise ValueError(f"Checkpoint receipt does not match the saved state: {path}")
    return state, receipt["sha256"]


def epoch_one_identity(identity, policy):
    parent = identity.copy()
    parent.pop("second_epoch_policy_sha256")
    parent["project_commit"] = policy["parent_project_sha"]
    return parent


def best_of(history):
    return min((entry for entry in history if entry["step"] > 0),
               key=lambda entry: (entry["validation"]["wer"], entry["validation"]["cer"], entry["step"]),
               default=None)


def optimizer_step(optimizer):
    return max((int(item["step"].item()) for item in optimizer.state.values()), default=0)


def train(recipe, frontend, frozen, sp, out, *, identity, warm_start, resume, stop, checkpoint_root,
          second_epoch=None):
    env = runtime()
    started = time.monotonic()
    data = frozen_receipt(frozen)
    train_records = load_frozen(frozen, "train")
    full_epoch = data["gate"] == EPOCH_GATE
    deadline = math.inf if full_epoch else started + FIT["session_seconds"]
    epoch_size = len(train_records)
    first_epoch_steps = epoch_steps(epoch_size)
    epoch_count = 2 if second_epoch is not None else 1
    if full_epoch:
        if stop is not None or not train_records or len(train_records) != data["selected"]["train"]["clips"]:
            raise ValueError("A full epoch uses the verified training manifest to determine its step count")
        stop = first_epoch_steps * epoch_count
    elif stop is None or not 1 <= stop <= FIT["max_steps"]:
        raise ValueError("Invalid absolute optimizer-step ceiling")
    if second_epoch is not None and (not full_epoch or resume is None):
        raise ValueError("A second epoch requires the original frozen splits and a resume checkpoint")
    if data["gate"] == TECHNICAL_GATE and (stop != 1 or resume is not None):
        raise ValueError("Technical freeze permits exactly one optimizer step from warm-start, without resume")
    validation = load_frozen(frozen, "validation")
    model = recipe.single().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=FIT["lr"], weight_decay=FIT["weight_decay"])
    write(out / "runtime.json", dict(**env, feature_options=frontend.options, identity=identity,
                                    seed=CFG["seed"], training=FIT, requested_step=stop,
                                    second_epoch_policy=second_epoch,
                                    session_seconds_limit=None if full_epoch else FIT["session_seconds"]))
    print(f"Training target: {stop} updates from {len(train_records):,} eligible train clips", flush=True)
    history, training_totals = [], dict(simple=0.0, pruned=0.0, combined=0.0, utterances=0, update_seconds=0.0)
    epoch_two_baseline = None
    if resume:
        state, parent_digest = load_verified_checkpoint(resume, identity if second_epoch is None else None)
        start = state["step"]
        if second_epoch is not None:
            if state["identity"] == epoch_one_identity(identity, second_epoch):
                if start != first_epoch_steps or parent_digest != second_epoch["parent_checkpoint_sha256"]:
                    raise ValueError("The second epoch must start from the pinned final checkpoint of epoch one")
            elif state["identity"] == identity and first_epoch_steps < start < stop:
                epoch_two_baseline = state["second_epoch_baseline"]
                if (epoch_two_baseline["step"] != first_epoch_steps
                        or epoch_two_baseline["checkpoint_sha256"] != second_epoch["parent_checkpoint_sha256"]):
                    raise ValueError("The interrupted run does not descend from the pinned first epoch")
            else:
                raise ValueError("Resume contract mismatch for the second epoch")
        if full_epoch:
            complete, partial = divmod(start, first_epoch_steps)
            if state["training_totals"]["utterances"] != complete * epoch_size + partial * FIT["batch_clips"]:
                raise ValueError("Resume cursor does not match the processed training clips")
        strict(model, state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if not start < stop or not optimizer.state or optimizer_step(optimizer) != start:
            raise ValueError("Resume requires an updated checkpoint and a greater target step")
        history, training_totals = state["history"], state["training_totals"]
        if second_epoch is not None and epoch_two_baseline is None:
            baseline = measure(model, recipe, frontend, validation, sp, time.monotonic() + FIT["eval_seconds"])
            earlier = history[-1]["validation"]
            counts_match = all(baseline[key] == earlier[key] for key in
                               ("word_errors", "reference_words", "character_errors", "reference_characters"))
            epoch_two_baseline = dict(step=start, checkpoint=history[-1]["checkpoint"],
                                      checkpoint_sha256=parent_digest, validation=baseline,
                                      training_totals=training_totals.copy(),
                                      matches_first_epoch_error_counts=counts_match)
            write(out / "second-epoch-baseline.json", epoch_two_baseline)
            print(f"Resume baseline {start} | empty {baseline['empty_normalized_texts']}/{baseline['utterances']}"
                  f" | WER {baseline['wer']:.2%} | CER {baseline['cer']:.2%}"
                  f" | error counts match epoch one: {counts_match}", flush=True)
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        resume_evidence = dict(parent_sha256=parent_digest, restored_step=start,
                               parent_project_commit=state["identity"]["project_commit"],
                               restored_optimizer_entries=len(optimizer.state),
                               optimizer_step_before_update=optimizer_step(optimizer), rng_restored=True)
        del state
    else:
        start, resume_evidence = 0, None
        strict(model, load_state(warm_start)["model"])

    def save(step):
        if shutil.disk_usage(out).free < FIT["min_free_bytes"]:
            raise OSError("Working disk is below the checkpoint reserve")
        path = out / f"step-{step:06}.pt"
        validation_result = measure(model, recipe, frontend, validation, sp,
                                    min(deadline, time.monotonic() + FIT["eval_seconds"]))
        entry = dict(step=step, validation=validation_result,
                     checkpoint=path.relative_to(checkpoint_root).as_posix())
        history.append(entry)
        state = dict(step=step, identity=identity, history=history,
                     model=model.state_dict(), optimizer=optimizer.state_dict(),
                     python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(), training_totals=training_totals)
        if epoch_two_baseline is not None:
            state["second_epoch_baseline"] = epoch_two_baseline
        atomic(path, lambda stream: torch.save(state, stream))
        loaded = load_state(path, identity)
        reload_model = recipe.single()
        strict(reload_model, loaded["model"])
        if any(not torch.equal(loaded["model"][key], value.detach().cpu())
               for key, value in state["model"].items()):
            raise ValueError("Strict serialized state round-trip differs")
        # Reload construction must not affect uninterrupted training RNG.
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        write(out / f"checkpoint-{step:06}.json", dict(**entry, sha256=sha(path), strict_reload=True))
        print(f"Checkpoint {step}/{stop} saved | validation WER {validation_result['wer']:.2%}"
              f" | CER {validation_result['cer']:.2%}"
              f" | empty {validation_result['empty_normalized_texts']}/{validation_result['utterances']}", flush=True)
        return path

    torch.cuda.reset_peak_memory_stats()
    latest = save(0) if not resume else resume
    step, epoch_cache, first = start, {}, None
    if second_epoch is not None:
        progress_steps = {first_epoch_steps + offset for offset in second_epoch["validation_offsets"]}
    with (out / "updates.jsonl").open("x") as log:
        while step < stop and time.monotonic() < deadline:
            step += 1
            batch = batch_at(train_records, step - 1, epoch_cache)
            update_start = time.monotonic()
            event = update(model, optimizer, frontend, batch, step, prove_update=step == start + 1)
            if full_epoch:
                torch.cuda.synchronize()
                event["update_seconds"] = time.monotonic() - update_start
                training_totals["update_seconds"] += event["update_seconds"]
            if first is None:
                event["optimizer_step_after_update"] = optimizer_step(optimizer)
                if event["optimizer_step_after_update"] != step:
                    raise ValueError("Optimizer step counter failed to advance")
                first = event
            for key, value in event["loss_sums"].items():
                training_totals[key] += value
            training_totals["utterances"] += event["utterances"]
            log.write(json.dumps(event, allow_nan=False) + "\n")
            log.flush()
            if full_epoch and (step % FIT["epoch_progress_interval"] == 0 or step == stop):
                mean = training_totals["update_seconds"] / step
                print(f"Step {step}/{stop} | train clips {training_totals['utterances']:,}"
                      f" | mean train batch {mean:.3f}s | remaining train batches ~{(stop - step) * mean / 60:.1f}min",
                      flush=True)
            if second_epoch is not None:
                periodic = step in progress_steps
            elif full_epoch:
                periodic = step % FIT["epoch_checkpoint_interval"] == 0 or step == FIT["epoch_progress_interval"]
            else:
                periodic = step in FIT["checkpoints"]
            if periodic or step == stop:
                latest = save(step)
    torch.cuda.synchronize()
    utterances = training_totals["utterances"]
    if full_epoch and (step != stop or utterances != epoch_size * epoch_count):
        raise ValueError("The run did not cover the planned full epochs")
    best = best_of(history)
    second_epoch_evidence = {}
    if epoch_two_baseline is not None:
        original_totals = epoch_two_baseline["training_totals"]
        second_epoch_utterances = utterances - original_totals["utterances"]
        second_epoch_evidence = dict(
            second_epoch_complete=True, second_epoch_baseline=epoch_two_baseline,
            second_epoch_selected=best_of([entry for entry in history if entry["step"] > first_epoch_steps]),
            second_epoch_train_utterances=second_epoch_utterances,
            second_epoch_mean_train_loss_per_utterance={
                key: (training_totals[key] - original_totals[key]) / second_epoch_utterances
                for key in ("simple", "pruned", "combined")
            },
        )
    write(out / "fit.json", dict(status="REVIEW_REQUIRED", data_gate=data["gate"],
          quality_gate=data.get("quality_gate", data["gate"]), data_limitations=data.get("limitations", []),
          requested_step=stop, optimizer_steps=step,
          first_epoch_complete=full_epoch,
          eligible_train_utterances=epoch_size, update_seconds=training_totals["update_seconds"] if full_epoch else None,
          durable_optimizer_step=history[-1]["step"], latest_checkpoint=latest.relative_to(checkpoint_root).as_posix(),
          history=history, selected=best, baseline=history[0], resume=resume_evidence, first_update=first,
          mean_train_loss_per_utterance=({key: training_totals[key] / utterances
                                          for key in ("simple", "pruned", "combined")} if utterances else None),
          train_utterances_processed=utterances, elapsed_seconds=time.monotonic() - started,
          peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
          peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(), **second_epoch_evidence))
