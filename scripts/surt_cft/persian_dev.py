"""Freeze a supplemental Persian Dev panel and compare selected CFT recognizers."""

import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from baseline_data import (canonical_hash, checked_copy, discover, hash_file, locate_shards,
                           pinned_path, read, read_rows, require, tokenizer_artifact, write)
from cft_assembly_audio import AssemblyAudioReader
from stage1_data import discover_named


MANIFEST = "PRIVATE-persian-dev.jsonl"
GROUPS = {"FA-clean": ("cv27", "clean"), "FA-noisy": ("neyshekar", "synthetic")}
COMPARISONS = {"S2-S4": ("S2", "S3", "S4"), "S4-S5": ("S4", "S5"), "S5-S6": ("S5", "S6")}


def checkpoints(inputs, cfg, policy):
    paths = discover_named(inputs, ["stage1-review.json"])["stage1-review.json"]
    exports = {}
    for stage, pin in policy["checkpoints"].items():
        path = pinned_path(paths, pin["review_sha256"], f"Notebook 44 {stage} stage1-review.json")
        report = read(path)
        identity = report["identity"]
        best, export = report["best"], report["selected_export"]
        require(identity["stage"] == stage and identity["data_freeze_id"] == cfg["data_freeze_id"]
                and identity["tokenizer_sha256"] == cfg["tokenizer_sha256"]
                and report["stage_complete"] and not report["test_scored"]
                and report["completed_blocks"] == report["planned_blocks"]
                and report["best_retention"]["within_proposed_margins"]
                and best["block"] == pin["block"] and best["step"] == pin["step"]
                and export["file"] == "stage1-selected-single.pt" and export["strict_reload"]
                and export["sha256"] == pin["export_sha256"], f"{stage} selected checkpoint mismatch")
        for name in ("baseline.py", "cft_baseline.py", "cft_metrics.py"):
            require(hash_file(Path(__file__).parent / name) == identity["source_sha256"][name],
                    f"{stage} scoring source differs: {name}")
        model = path.parent / export["file"]
        require(model.is_file() and hash_file(model) == pin["export_sha256"],
                f"Attach the complete {stage} output including stage1-selected-single.pt")
        exports[stage] = (report, model)
        print(f"Verified {stage} | selected block {best['block']} | update {best['step']:,}", flush=True)
    stages = sorted(exports)
    for parent, child in zip(stages, stages[1:]):
        identity = exports[child][0]["identity"]
        require(identity["parent_review_sha256"] == policy["checkpoints"][parent]["review_sha256"]
                and identity["parent_sha256"] == exports[parent][0]["best"]["sha256"],
                f"{child} is not descended from selected {parent}")
    return exports


def rejected_ids(root, freeze):
    """Verify the complete decision ledger, retaining only exclusion IDs."""
    decisions = {}
    for path in sorted((root / "decisions").glob("review-*.json")):
        receipt = read(path)
        if receipt["phase"] != "panels" or receipt["plan_id"] != freeze["panel_plan_id"]:
            continue
        require(canonical_hash({k: v for k, v in receipt.items() if k != "receipt_sha256"})
                == receipt["receipt_sha256"], "Invalid listening receipt")
        for item in receipt["items"]:
            require(decisions.setdefault(item["id"], item) == item, "Conflicting listening decisions")
    require(canonical_hash([decisions[key] for key in sorted(decisions)]) == freeze["panel_review_decisions_sha256"],
            "Attach the original Notebook 41 output including the decisions directory")
    return {key for key, value in decisions.items() if value["decision"] == "reject"}


def select(catalogue, train, fixed, rejected, policy):
    from quality_freeze import diverse_order, reference_hash
    from prepare_data import records

    prompts = {reference_hash(row) for row in records(train) if row["language"] == "fa" and row["split"] == "train"}
    excluded = {key: {row[key] for row in fixed} for key in ("id", "base_id", "waveform_sha256")}
    pools = defaultdict(list)
    for row in records(catalogue):
        if row["split"] != "dev" or row["group"] not in GROUPS:
            continue
        group = row["group"]
        require((row["corpus"], row["condition"]) == GROUPS[group] and row["language"] == "fa"
                and row["sample_rate"] == 16000
                and row["num_samples"] > 0 and row["text_normalized"].strip(), "Invalid Persian Dev candidate")
        if row["id"] in rejected or any(row[key] in values for key, values in excluded.items()):
            continue
        if group == "FA-clean" and row["energy_contrast_band"] != "high":
            continue
        row["reference_sha256"] = reference_hash(row)
        row["prompt_seen_in_train"] = row["reference_sha256"] in prompts
        pools[group].append(row)

    selected, stats = [], {}
    n = policy["clips_per_group"]
    for group in GROUPS:
        pool = pools[group]
        require(len(pool) >= n, f"Insufficient eligible {group} Dev recordings: {len(pool)}")
        if group == "FA-clean":
            seen = [row for row in pool if row["prompt_seen_in_train"]]
            unseen = [row for row in pool if not row["prompt_seen_in_train"]]
            take_seen = min(len(seen), max(n // 2, n - len(unseen)))
            chosen = diverse_order(seen, policy, group + "/seen", take_seen)
            chosen.extend(diverse_order(unseen, policy, group + "/unseen", n - take_seen))
        else:
            chosen = diverse_order(pool, policy, group, n)
        selected.extend(chosen)
        stats[group] = {
            "eligible": len(pool), "clips": len(chosen),
            "hours": sum(r["num_samples"] for r in chosen) / 16000 / 3600,
            "known_speakers": len({r["speaker_id"] for r in chosen if r.get("speaker_id")}),
            "unknown_speaker_clips": sum(not r.get("speaker_id") for r in chosen),
            "seen_prompts": sum(r["prompt_seen_in_train"] for r in chosen),
        }
        print(group, stats[group], flush=True)
    for key in excluded:
        require(len({row[key] for row in selected}) == 2 * n, f"Repeated Dev identity: {key}")
    return selected, stats


def prepare(args, cfg, policy):
    from quality_freeze import check_object, manifest_hash
    from assemble_data import write_rows

    root = args.root
    found = discover(args.inputs)
    checkpoints(args.inputs, cfg, policy)
    freeze_path = pinned_path([p for p in found["data-freeze.json"] if (p.parent / "PRIVATE-noise.jsonl").is_file()],
                              cfg["data_freeze_report_sha256"], "Notebook 41 data-freeze.json")
    freeze = read(freeze_path)
    check_object(freeze, "data_freeze_id")
    require(freeze["data_freeze_id"] == cfg["data_freeze_id"] and freeze["global_split_frozen"]
            and freeze["known_exact_identity_splits_disjoint"] and not freeze["test_scored"],
            "Unexpected frozen split")
    train_root = freeze_path.parent.parent
    rejected = rejected_ids(train_root, freeze)
    train = train_root / "PRIVATE-train.jsonl"
    noise_path = freeze_path.parent / "PRIVATE-noise.jsonl"
    for path in (train, noise_path):
        manifest_hash(path, freeze["manifests"][path.name])
    # The original Dev inventory is used for exclusion and tokenizer parity only.
    fixed_path = root / "PRIVATE-dev.jsonl"
    checked_copy(freeze_path.parent / fixed_path.name, fixed_path, freeze["manifests"][fixed_path.name])
    fixed = read_rows(fixed_path)
    require(len(fixed) == 256 and all(r["split"] == "dev" for r in fixed), "Unexpected original Dev panel")
    tokenizer_artifact(root, found, cfg, args.tokenizer_override)
    quality = read(args.source / "quality_freeze.json")
    assembly = pinned_path(found["assembly-review.json"], cfg["assembly_report_sha256"], "Notebook 40 assembly")
    assembly_report = read(assembly)
    # Notebook 40 audits candidate splits. Only Notebook 41 signs the final freeze above.
    require(freeze["assembly_report_sha256"] == quality["assembly_report_sha256"] == hash_file(assembly),
            "Notebook 41 references a different Notebook 40 assembly")
    require(assembly_report["attempt"] == quality["assembly_attempt"]
            and assembly_report["known_exact_identity_splits_disjoint"]
            and assembly_report["all_groups_splits_nonempty"], "Notebook 40 candidate splits differ")
    require(assembly_report["manifests"] == quality["assembly_manifests"], "Notebook 40 manifest pins differ")
    catalogue = assembly.parent / "PRIVATE-unified-candidates.jsonl"
    manifest_hash(catalogue, quality["assembly_manifests"][catalogue.name])
    rows, stats = select(catalogue, train, fixed, rejected, policy)
    noise = {row["id"]: row for row in read_rows(noise_path) if row["split"] == "dev"}
    used = {row["noise_recipe"]["noise_id"] for row in rows if row["condition"] == "synthetic"}
    require(used <= noise.keys(), "Missing MUSAN Dev noise")
    needed = {row["shard_id"] for row in rows} | {noise[key]["shard_id"] for key in used}
    reader = AssemblyAudioReader(locate_shards(found, cfg, needed), {})
    args.cache.mkdir(parents=True, exist_ok=True)
    required = sum(2 * r["num_samples"] + 256 for r in rows) + cfg["reserve_gib"] * 1024**3
    require(shutil.disk_usage(args.cache).free >= required, "Insufficient free space for temporary Dev PCM")
    start = time.monotonic()
    for index, row in enumerate(rows):
        pcm, evidence = reader.render(row, noise)
        require(pcm.dtype == np.dtype("<i2") and pcm.shape == (row["num_samples"],), "Unexpected 16 kHz PCM")
        digest = hashlib.sha256(pcm.tobytes()).hexdigest()
        if row["condition"] == "synthetic":
            require(abs(evidence["measured_snr_db"] - row["noise_recipe"]["snr_db"]) < 1e-6, "Dev SNR differs")
        else:
            require(digest == row["waveform_sha256"], "CV27 Dev PCM differs")
        row["eval_waveform_sha256"] = digest
        path = args.cache / f"{index:04d}.npy"
        if path.exists():
            require(np.array_equal(np.load(path, allow_pickle=False), pcm), "Existing cache differs, use a fresh run")
        else:
            with tempfile.NamedTemporaryFile(dir=args.cache, delete=False) as stream:
                np.save(stream, pcm, allow_pickle=False)
            Path(stream.name).rename(path)
        if (index + 1) % 100 == 0 or index + 1 == len(rows):
            print(f"Verified Dev audio {index+1}/{len(rows)} | {time.monotonic()-start:.1f} s", flush=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        temp = Path(folder) / MANIFEST
        write_rows(temp, rows)
        manifest_sha = hash_file(temp)
        checked_copy(temp, root / MANIFEST, manifest_sha)
    panel = {"split": "dev", "test_scored": False, "data_freeze_id": cfg["data_freeze_id"],
             "assembly_sha256": hash_file(assembly), "tokenizer_sha256": cfg["tokenizer_sha256"],
             "seed": policy["seed"], "manifest_sha256": manifest_sha, "groups": stats,
             "original_dev_excluded": len(fixed), "manual_rejections_excluded": True,
             "panel_decisions_sha256": freeze["panel_review_decisions_sha256"],
             "noise": "MUSAN Dev, frozen recipe", "distinct_noise_recordings": len(used),
             "selection": "Speaker/source rounds, CV27 high contrast, balance seen/unseen prompts where available",
             "quality": "Automated eligibility and PCM verification, no new individual listening review",
             "limitations": "Release-scoped identities and exact hashes only. Single-speaker status is not individually certified."}
    panel["panel_id"] = canonical_hash(panel)
    require(panel["panel_id"] == policy["panel_id"], "The reconstructed panel differs from the original Notebook 46 panel")
    if (root / "panel-review.json").exists():
        require(read(root / "panel-review.json") == panel, "Existing panel differs, use a fresh run")
    write(root / "panel-review.json", panel)
    print(f"Frozen panel {panel['panel_id']} | {len(rows)} clips", flush=True)


def paired(rows, a, b, policy):
    """Resample the same speaker/source clusters for both models, weighting by reference counts."""
    results = {}
    for group in GROUPS:
        clusters = defaultdict(lambda: np.zeros(4, dtype=np.int64))
        for row, left, right in zip(rows, a, b, strict=True):
            require(row["id"] == left["id"] == right["id"], "Paired clip order changed")
            if row["group"] != group:
                continue
            x, y = left["counts"], right["counts"]
            require(x["reference_words"] == y["reference_words"]
                    and x["reference_characters"] == y["reference_characters"], "Reference counts differ")
            clusters[row.get("speaker_id") or row["source_id"]] += (
                y["word_errors"] - x["word_errors"], x["reference_words"],
                y["character_errors"] - x["character_errors"], x["reference_characters"])
        values = np.stack(list(clusters.values()))
        total = values.sum(axis=0)
        require(len(values) >= 2 and np.all(total[1::2] > 0), "Insufficient paired reference clusters")
        rng = np.random.default_rng(policy["seed"])
        draws = []
        for _ in range(policy["bootstrap_replicates"]):
            sample = values[rng.integers(len(values), size=len(values))].sum(axis=0)
            draws.append(100 * sample[::2] / sample[1::2])
        bounds = np.percentile(draws, (2.5, 97.5), axis=0)
        delta = 100 * total[::2] / total[1::2]
        results[group] = {"clusters": len(values), "delta_wer_pp": float(delta[0]), "delta_cer_pp": float(delta[1]),
                          "wer_95ci_pp": bounds[:, 0].tolist(), "cer_95ci_pp": bounds[:, 1].tolist()}
    return results


def evaluate(args, cfg, policy):
    import torch
    from baseline import Frontend, environment, load_tokenizers, prediction, subgroups
    from cft_baseline import Recipe, strict_load
    from cft_metrics import score

    root = args.root
    panel = read(root / "panel-review.json")
    require(panel["panel_id"] == policy["panel_id"] == canonical_hash({k: v for k, v in panel.items() if k != "panel_id"})
            and panel["data_freeze_id"] == cfg["data_freeze_id"] and panel["tokenizer_sha256"] == cfg["tokenizer_sha256"]
            and panel["manifest_sha256"] == hash_file(root / MANIFEST), "Frozen panel differs")
    rows = read_rows(root / MANIFEST)
    require(len(rows) == 2 * policy["clips_per_group"] and all(r["split"] == "dev" and r["language"] == "fa"
            and r["group"] in GROUPS and r["reference_sha256"] == canonical_hash(["fa", r["text_normalized"]])
            for r in rows), "Unexpected Persian Dev manifest")
    exports = checkpoints(args.inputs, cfg, policy)
    runtime = environment(root, args.source, cfg)
    recipe = Recipe(args.icefall, cfg)
    _, tokenizer = load_tokenizers(root, cfg, args.source)
    features = Frontend().features(args.cache, rows)
    predictions, metrics = {}, {}
    with torch.inference_mode():
        for stage, (report, path) in exports.items():
            state = torch.load(path, map_location="cpu", weights_only=True)
            pin = policy["checkpoints"][stage]
            require(state["identity"] == report["identity"] and state["stage_complete"]
                    and state["block"] == pin["block"] and state["step"] == pin["step"]
                    and state["vocab_size"] == tokenizer.size, f"Invalid {stage} export")
            model = strict_load(recipe.factory(tokenizer.size, "single"), state["model"]).cuda().eval()
            details = []
            start = time.monotonic()
            for index, (row, feature) in enumerate(zip(rows, features, strict=True)):
                encoded, lens = recipe.encode(model, "single", feature.cuda())
                ids = recipe.full_search(model=model, encoder_out=encoded, encoder_out_lens=lens)
                texts = prediction(tokenizer, ids, tokenizer.size)
                ref, hypotheses, assigned, counts = score(row["text_normalized"], texts, "fa")
                details.append({"id": row["id"], "group": row["group"], "corpus": row["corpus"],
                                "condition": row["condition"], "prompt_seen_in_train": row["prompt_seen_in_train"],
                                "original_sample_rate": row.get("original_sample_rate"),
                                "reference": ref, "hypotheses": hypotheses, "assigned_branch": assigned, "counts": counts})
                if (index + 1) % 100 == 0 or index + 1 == len(rows):
                    print(f"{stage} | decoded {index+1}/{len(rows)} | {time.monotonic()-start:.1f} s", flush=True)
            groups, strata = subgroups(details)
            require(all(groups[g]["clips"] == policy["clips_per_group"] for g in GROUPS), "Incomplete scores")
            predictions[stage] = details
            metrics[stage] = {"checkpoint": pin, "groups": groups, "strata": strata,
                              "elapsed_seconds": time.monotonic() - start}
            write(root / f"PRIVATE-{stage}-predictions.json", details)
            del model, state
            torch.cuda.empty_cache()
    changes = {f"{later}_minus_{earlier}": paired(rows, predictions[earlier], predictions[later], policy)
               for earlier, later in combinations(sorted(predictions), 2)}
    write(root / "persian-dev-review.json", {"panel": panel, "models": metrics, **changes,
          "bootstrap": {"unit": "speaker or source", "seed": policy["seed"], "replicates": policy["bootstrap_replicates"]},
          "decoder": "single recognizer, Icefall greedy_search_batch, same as Notebook 44",
          "scoring": "cft_metrics.score, fa", "icefall_revision": cfg["icefall_revision"], "runtime": runtime,
          "test_scored": False})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=("prepare", "evaluate"), required=True)
    parser.add_argument("--comparison", choices=COMPARISONS, default="S2-S4")
    for name in ("root", "inputs", "source", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--icefall", type=Path)
    parser.add_argument("--tokenizer-override", default="")
    args = parser.parse_args()
    cfg, policy = read(args.source / "baseline.json"), read(args.source / "persian_dev.json")
    policy["checkpoints"] = {stage: policy["checkpoints"][stage] for stage in COMPARISONS[args.comparison]}
    if args.action == "prepare":
        prepare(args, cfg, policy)
    else:
        require(args.icefall is not None, "Missing pinned Icefall checkout")
        evaluate(args, cfg, policy)


if __name__ == "__main__":
    main()
