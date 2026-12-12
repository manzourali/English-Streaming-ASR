"""Audit Persian target labels and actual encoder lengths, without optimizer updates."""

import argparse
from collections import Counter
import math
from pathlib import Path
import random
import time

import torch

from fit import FIT, Frontend, fingerprint, load_frozen, load_state, losses, runtime
from phase_common import CFG, ROOT, head, normalize_rows, normalize_text, read, sha, verify, write, write_rows
from recognition import Recipe, persian_tokenizer, strict
from run import certification


def audit_labels(records, sp):
    counts = Counter(dict(clips=len(records), label_tokens=0, unknown_tokens=0, clips_with_unknown=0,
                          reference_mismatch=0, filtered_reference=0, invalid_ids=0, reencode_mismatch=0,
                          unknown_count_mismatch=0, roundtrip_mismatch_without_unk=0))
    issues = []
    vocab = sp.vocab_size()
    for index, row in enumerate(records):
        original = row["text_original"]
        reference = row["text_normalized"]
        labels = row.get("labels")
        normalized, _ = normalize_rows([original], keep_mixed_script=True)
        rebuilt = sp.encode(normalized[0], out_type=int) if normalized else []
        flags = []
        if normalize_text(original) != reference or (normalized and normalized[0] != reference):
            flags.append("reference_mismatch")
        if not normalized:
            flags.append("filtered_reference")
        if not isinstance(labels, list) or not labels or len(labels) > CFG["data"]["max_label_pieces"] or any(
            type(token) is not int or not 2 <= token < vocab for token in labels
        ):
            flags.append("invalid_ids")
        else:
            counts["label_tokens"] += len(labels)
            unknown = labels.count(2)
            counts["unknown_tokens"] += unknown
            counts["clips_with_unknown"] += bool(unknown)
            if row.get("unknown") != unknown:
                flags.append("unknown_count_mismatch")
            if unknown == 0 and normalize_text(sp.decode(labels)) != reference:
                flags.append("roundtrip_mismatch_without_unk")
        if rebuilt != labels:
            flags.append("reencode_mismatch")
        counts.update(flags)
        if flags:
            issues.append(dict(index=index, flags=flags, text_original=original,
                               text_normalized=reference, stored_ids=labels, reencoded_ids=rebuilt))
    counts = dict(counts)
    counts["unknown_rate"] = counts["unknown_tokens"] / max(1, counts["label_tokens"])
    return counts, issues


def train_sample(records, uniform_count, dense_count):
    uniform = sorted(random.Random(CFG["seed"]).sample(range(len(records)), uniform_count))
    chosen = set(uniform)
    remaining = (i for i in range(len(records)) if i not in chosen)
    # This ratio is only for sampling. All reported ratios use measured encoder lengths.
    dense = sorted(remaining, key=lambda i: (-len(records[i]["labels"]) / records[i]["duration_seconds"], i))
    return [(i, "uniform") for i in uniform] + [(i, "high_density") for i in dense[:dense_count]]


@torch.no_grad()
def audit_frames(model, frontend, records, selection, split, deadline):
    rows, failures = [], []
    training_path = split == "train"
    model.train(training_path)
    batch_size = FIT["batch_clips"] if training_path else 1
    max_symbols = FIT["decode_max_symbols_per_frame"]

    for offset in range(0, len(selection), batch_size):
        if time.monotonic() >= deadline:
            raise TimeoutError("BPE/frame audit exceeded its time budget")
        chosen = selection[offset:offset + batch_size]
        batch = [records[index] for index, _ in chosen]
        captured = []
        try:
            x, lengths = frontend.batch(batch)
            if training_path:
                def capture_encoder(_module, _inputs, output):
                    captured.append(output)
                hook = model.encoder.register_forward_hook(capture_encoder)
                try:
                    _, batch_losses = losses(model, x, lengths, batch)
                finally:
                    hook.remove()
                (encoded, encoded_lengths), = captured
            else:
                encoded, encoded_lengths = model.encoder(x, lengths)
                batch_losses = None
            if (encoded.ndim != 3 or encoded.shape[0] != len(batch) or encoded_lengths.shape != lengths.shape):
                raise ValueError("Unexpected encoder batch shape")
            feature_lengths = lengths.tolist()
            output_lengths = encoded_lengths.tolist()
            for row_number, ((index, group), record, features, frames) in enumerate(
                zip(chosen, batch, feature_lengths, output_lengths, strict=True)
            ):
                target_length = len(record["labels"])
                valid_length = 0 < frames <= encoded.shape[1]
                finite = valid_length and bool(encoded[row_number, :frames].isfinite().all().item())
                expected = (((features - 7) // 2) + 1) // 2
                rows.append(dict(index=index, group=group, target_pieces=target_length,
                                 feature_frames=features, encoder_frames=frames,
                                 padded_encoder_frames=encoded.shape[1], expected_encoder_frames=expected,
                                 valid_length=valid_length, finite=finite,
                                 pieces_per_frame=target_length / frames if valid_length else None,
                                 exceeds_greedy_capacity=target_length > frames * max_symbols if valid_length else None,
                                 train_batch_loss=batch_losses,
                                 text_original=record["text_original"], text_normalized=record["text_normalized"],
                                 token_ids=record["labels"]))
        except (ValueError, AssertionError, RuntimeError, FloatingPointError) as error:
            failures.append(dict(indices=[index for index, _ in chosen], kind=type(error).__name__, detail=str(error)))
    return rows, failures


def summarize_frames(rows, failures, selected):
    ratios = [row["pieces_per_frame"] for row in rows if row["pieces_per_frame"] is not None]
    ratios.sort()
    return dict(selected=selected, measured=len(rows), failed_batches=len(failures),
                failed_clips=sum(len(batch["indices"]) for batch in failures),
                invalid_encoder_lengths=sum(not row["valid_length"] for row in rows),
                encoder_formula_mismatches=sum(row["encoder_frames"] != row["expected_encoder_frames"] for row in rows),
                nonfinite_valid_outputs=sum(row["valid_length"] and not row["finite"] for row in rows),
                clips_exceeding_greedy_capacity=sum(row["exceeds_greedy_capacity"] is True for row in rows),
                pieces_per_frame_p50=ratios[math.ceil(0.50 * len(ratios)) - 1] if ratios else None,
                pieces_per_frame_p95=ratios[math.ceil(0.95 * len(ratios)) - 1] if ratios else None,
                pieces_per_frame_max=max(ratios) if ratios else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "epoch-one", "icefall", "clips", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if not Path("/kaggle/input").is_dir():
        parser.error("Use the existing Kaggle runtime and CV27 inputs")
    policy = read(args.policy)
    if head(ROOT) != policy["training_project_sha"]:
        raise ValueError("Use the pinned CV27 training source checkout")
    started = time.monotonic()
    env = runtime()
    deadline = started + policy["session_seconds"]
    frozen = args.epoch_one / "freeze"
    verify(frozen / "frozen.json", policy["frozen_sha256"])
    warm_start = certification(args.epoch_one / "audit", policy["warm_start_project_sha"])
    verify(warm_start, policy["warm_start_sha256"])
    sp, _ = persian_tokenizer()
    data = {split: load_frozen(frozen, split) for split in ("train", "validation")}
    if len(data["validation"]) != CFG["data"]["validation_clips"]:
        raise ValueError("The audit requires the original fixed validation manifest")
    if not args.clips.is_dir():
        raise FileNotFoundError(f"Restore the original CV27 clip cache: {args.clips}")

    label_results = {}
    for split, records in data.items():
        stats, issues = audit_labels(records, sp)
        label_results[split] = stats
        write_rows(args.out / f"PRIVATE-label-issues-{split}.jsonl", issues)
        print(f"{split} BPE | rows {stats['clips']:,} | re-encode mismatches {stats['reencode_mismatch']}"
              f" | invalid IDs {stats['invalid_ids']} | unknown {stats['unknown_tokens']}/{stats['label_tokens']}",
              flush=True)

    # Invalid IDs cannot be passed to CUDA embedding kernels.
    unsafe_labels = any(stats["invalid_ids"] for stats in label_results.values())
    frame_results = {}
    if not unsafe_labels:
        recipe = Recipe(args.icefall)
        model = recipe.single().cuda()
        strict(model, load_state(warm_start)["model"])
        frontend = Frontend(args.clips)
        selection = {
            "train": train_sample(data["train"], policy["train_uniform_clips"], policy["train_dense_clips"]),
            "validation": [(i, "fixed_validation") for i in range(len(data["validation"]))],
        }
        for split in ("validation", "train"):
            rows, errors = audit_frames(model, frontend, data[split], selection[split], split, deadline)
            write_rows(args.out / f"PRIVATE-frame-details-{split}.jsonl", rows)
            write_rows(args.out / f"PRIVATE-frame-errors-{split}.jsonl", errors)
            stats = summarize_frames(rows, errors, len(selection[split]))
            frame_results[split] = stats
            print(f"{split} frames | measured {stats['measured']}/{stats['selected']}"
                  f" | formula mismatches {stats['encoder_formula_mismatches']}"
                  f" | above greedy capacity {stats['clips_exceeding_greedy_capacity']}"
                  f" | failed clips {stats['failed_clips']}", flush=True)

    report = args.out / "bpe-frame-audit.json"
    write(report, dict(scope="cv27_bpe_encoder_frame_audit", environment=env, policy=policy,
                       identity=fingerprint(frozen, head(ROOT), policy["warm_start_sha256"]),
                       manifest_sha256={split: sha(frozen / f"{split}.jsonl") for split in data},
                       labels=label_results, frames=frame_results, frames_skipped_for_invalid_ids=unsafe_labels,
                       greedy_max_symbols_per_frame=FIT["decode_max_symbols_per_frame"],
                       elapsed_seconds=time.monotonic() - started))
    print(f"Share only the aggregate report: {report}", flush=True)


if __name__ == "__main__":
    main()
