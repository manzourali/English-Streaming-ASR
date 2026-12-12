"""Audit next-token scores with the true prefix on fixed CV27 validation examples."""

import argparse
from collections import Counter
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
import torch

from fit import FIT, Frontend, epoch_one_identity, load_frozen, load_verified_checkpoint, runtime
from phase_common import CFG, ROOT, head, normalize_text, read, sha, write, write_rows
from recognition import Recipe, persian_tokenizer, strict
from run import EPOCH2_PATH, training_identity
from streaming_asr.metrics.asr import _edit_distance


def align_reference(blank, reference):
    """Select the highest-score monotonic path with a blank or one reference token per frame."""
    frames, pieces = reference.shape
    scores = np.full(pieces + 1, -np.inf)
    scores[0] = 0.0
    emitted = np.zeros((frames, pieces), dtype=bool)
    for frame in range(frames):
        stay = scores + blank[frame]
        emit = scores[:-1] + reference[frame]
        emitted[frame] = emit > stay[1:]
        stay[1:] = np.maximum(emit, stay[1:])
        scores = stay
    if not np.isfinite(scores[-1]):
        raise ValueError("No complete reference alignment within the one-token-per-frame budget")
    chosen = np.empty(pieces, dtype=np.int64)
    prefix = pieces
    for frame in range(frames - 1, -1, -1):
        if prefix == 0:
            break
        if emitted[frame, prefix - 1]:
            prefix -= 1
            chosen[prefix] = frame
    if prefix != 0:
        raise ValueError("Reference alignment traceback did not reach the initial state")
    return chosen


def reference_scores(model, encoded, labels, frame_chunk):
    blank_id = model.decoder.blank_id
    target = torch.tensor(labels, device=encoded.device, dtype=torch.int64)
    start = target.new_full((1,), blank_id)
    # Match the single-speaker training decoder input: blank followed by the reference.
    prefix = torch.cat((start, target)).unsqueeze(0)
    predictor = model.joiner.decoder_proj(model.decoder(prefix)).unsqueeze(1)
    acoustic = model.joiner.encoder_proj(encoded)
    blank, reference, rank, margin = [], [], [], []
    for frames in acoustic.split(frame_chunk, dim=1):
        logits = model.joiner(frames.unsqueeze(2), predictor, project_input=False).squeeze(0)
        if not logits.isfinite().all().item():
            raise FloatingPointError("Nonfinite joiner logits in the reference-prefix audit")
        log_probs = logits.log_softmax(-1)
        indices = target.reshape(1, -1, 1).expand(logits.shape[0], -1, 1)
        candidates = logits[:, :-1, :]
        true_logits = candidates.gather(-1, indices).squeeze(-1)
        blank.append(log_probs[..., blank_id].cpu().numpy())
        reference.append(log_probs[:, :-1, :].gather(-1, indices).squeeze(-1).cpu().numpy())
        rank.append((1 + (candidates[..., 3:] > true_logits.unsqueeze(-1)).sum(-1)).cpu().numpy())
        margin.append((true_logits - candidates[..., blank_id]).cpu().numpy())

    reference = np.concatenate(reference)
    chosen = align_reference(np.concatenate(blank), reference)
    at_token = np.arange(len(labels))
    return dict(frames=chosen.tolist(), lexical_rank=np.concatenate(rank)[chosen, at_token].tolist(),
                reference_minus_blank=np.concatenate(margin)[chosen, at_token].tolist(),
                reference_log_probability=reference[chosen, at_token].tolist())


@torch.inference_mode()
def score_checkpoint(model, recipe, frontend, sp, validation, indices, policy, deadline, out):
    sums = Counter()
    details = []
    for index in indices:
        if time.monotonic() >= deadline:
            raise TimeoutError("The reference-prefix audit exceeded its time budget")
        row = validation[index]
        x, lengths = frontend.batch([row])
        encoded, output_lengths = model.encoder(x, lengths)
        frames = int(output_lengths.item())
        if not 0 < frames <= encoded.shape[1]:
            raise ValueError(f"Invalid encoder length at validation index {index}")
        encoded = encoded[:, :frames]
        if len(row["labels"]) > frames or not encoded.isfinite().all().item():
            raise ValueError(f"Invalid encoder output or alignment capacity at validation index {index}")
        metrics = reference_scores(model, encoded, row["labels"], policy["joiner_frame_chunk"])
        hypothesis_ids = recipe.greedy(model, encoded, max_sym_per_frame=FIT["decode_max_symbols_per_frame"])
        hypothesis = normalize_text(sp.decode(hypothesis_ids))
        ref = row["text_normalized"]
        ref_words, hyp_words = ref.split(), hypothesis.split()
        ref_chars, hyp_chars = list("".join(ref_words)), list("".join(hyp_words))
        sums.update(clips=1, reference_pieces=len(row["labels"]),
                    lexical_top1=sum(rank == 1 for rank in metrics["lexical_rank"]),
                    lexical_top5=sum(rank <= 5 for rank in metrics["lexical_rank"]),
                    reference_beats_blank=sum(value > 0 for value in metrics["reference_minus_blank"]),
                    reference_log_probability=sum(metrics["reference_log_probability"]),
                    empty_normalized_texts=int(not hypothesis), emitted_tokens=len(hypothesis_ids),
                    word_errors=_edit_distance(ref_words, hyp_words), reference_words=len(ref_words),
                    character_errors=_edit_distance(ref_chars, hyp_chars), reference_characters=len(ref_chars))
        details.append(dict(index=index, text_normalized=ref, target_ids=row["labels"],
                            greedy_text=hypothesis, greedy_ids=hypothesis_ids, encoder_frames=frames,
                            **metrics))

    write_rows(out, details)
    result = dict(sums)
    result.update(wer=sums["word_errors"] / sums["reference_words"],
                  cer=sums["character_errors"] / sums["reference_characters"],
                  lexical_top1_rate=sums["lexical_top1"] / sums["reference_pieces"],
                  lexical_top5_rate=sums["lexical_top5"] / sums["reference_pieces"],
                  reference_beats_blank_rate=sums["reference_beats_blank"] / sums["reference_pieces"],
                  mean_reference_log_probability=sums["reference_log_probability"] / sums["reference_pieces"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "epoch-one", "epoch-two", "icefall", "clips", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if not Path("/kaggle/input").is_dir():
        parser.error("Use the existing Kaggle runtime and CV27 inputs")
    policy = read(args.policy)
    if head(ROOT) != policy["training_project_sha"]:
        raise ValueError("Use the pinned CV27 training checkout")
    if FIT["decode_max_symbols_per_frame"] != 1:
        raise ValueError("This audit mirrors the pinned one-symbol-per-frame greedy configuration")
    started = time.monotonic()
    env = runtime()
    deadline = started + policy["session_seconds"]
    frozen = args.epoch_one / "freeze"
    validation = load_frozen(frozen, "validation")
    fit_path = args.epoch_two / "fit/fit.json"
    fit = read(fit_path)
    if not fit["second_epoch_complete"] or len(validation) != CFG["data"]["validation_clips"]:
        raise ValueError("The audit requires the completed second epoch and original fixed validation")
    sp, _ = persian_tokenizer()
    selected = sorted(random.Random(CFG["seed"]).sample(range(len(validation)), policy["validation_sample_clips"]))
    indices = [i for i in selected if validation[i]["labels"]
               and all(3 <= token < sp.vocab_size() for token in validation[i]["labels"])]
    if not indices:
        raise ValueError("The fixed sample has no records with lexical reference tokens")
    second_epoch = read(EPOCH2_PATH)
    audit_args = SimpleNamespace(audit=args.epoch_one / "audit", frozen=frozen)
    _, second_identity = training_identity(audit_args, second_epoch)
    first_identity = epoch_one_identity(second_identity, second_epoch)
    checkpoints = (
        (args.epoch_one, first_identity, fit["baseline"]),
        (args.epoch_one, first_identity, fit["second_epoch_baseline"]),
        (args.epoch_two, second_identity, fit["second_epoch_selected"]),
        (args.epoch_two, second_identity, fit["history"][-1]),
    )

    recipe = Recipe(args.icefall)
    frontend = Frontend(args.clips)
    model = recipe.single().cuda().eval()
    results = {}
    for run_dir, identity, entry in checkpoints:
        step = entry["step"]
        if step in results:
            continue
        checkpoint = run_dir / "fit" / Path(entry["checkpoint"]).name
        state, digest = load_verified_checkpoint(checkpoint, identity)
        if state["step"] != step:
            raise ValueError(f"Checkpoint cursor mismatch at step {step}")
        strict(model, state["model"])
        del state
        metrics = score_checkpoint(model, recipe, frontend, sp, validation, indices, policy, deadline,
                                   args.out / f"PRIVATE-reference-prefix-{step:06}.jsonl")
        results[step] = dict(checkpoint_sha256=digest, identity=identity, metrics=metrics)
        print(f"Step {step:>5} | greedy empty {metrics['empty_normalized_texts']}/{metrics['clips']}"
              f" | WER {metrics['wer']:.2%} | CER {metrics['cer']:.2%}"
              f" | ref top-1 lexical {metrics['lexical_top1_rate']:.2%}"
              f" | ref beats blank {metrics['reference_beats_blank_rate']:.2%}", flush=True)

    report = args.out / "reference-prefix-audit.json"
    write(report, dict(scope="cv27_reference_prefix_validation_diagnostic", environment=env, policy=policy,
                       fit_sha256=sha(fit_path), validation_sha256=sha(frozen / "validation.jsonl"),
                       sample_seed=CFG["seed"], selected_indices=selected, measured_indices=indices,
                       excluded_nonlexical_reference_clips=len(selected) - len(indices), steps=results,
                       alignment="Viterbi with blank or one reference token per frame",
                       elapsed_seconds=time.monotonic() - started))
    print(f"Share only the aggregate report: {report}", flush=True)


if __name__ == "__main__":
    main()
