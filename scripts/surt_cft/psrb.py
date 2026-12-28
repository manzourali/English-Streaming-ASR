"""External PSRB evaluation of the selected S4 single-speaker recognizer."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
import shutil
import time
import unicodedata

import numpy as np

from baseline_data import discover, hash_file, pinned_path, read, require, write
from cft_audio import decode_pcm
from cft_metrics import aggregate, normalize, score
from persian_dev import MANIFEST, checkpoints


REPO = "PartAI/PSRB"
REVISION = "626745e790667d6cbf70bdb10a260d3af90ed2d2"
FILES = {f"Files/audio_{i}.wav" for i in range(1, 345)}


def labels(path):
    # This release has misplaced header labels and an unquoted line break in audio_234.
    # Anchor records on WAV paths, keeping the complete transcript until the metadata suffix.
    text = path.read_text(encoding="utf-8-sig")
    header, *records = re.split(r'(?m)(?=^"?Files/audio_\d+\.wav"?,)', text)
    require(next(csv.reader([header.strip()]))[:4] ==
            ["audio_path", "audio_duration", "number_of_speakers", "text"], "Unexpected PSRB header")
    rows = {}
    for record in records:
        fields = next(csv.reader([" ".join(record.strip().splitlines())], strict=True))
        name, *values = fields
        require(name in FILES and name not in rows and len(values) >= 11, "Unexpected PSRB record")
        transcript = ",".join(values[:-10]).strip()
        duration, speakers, _, _, accents, formality, _, source, environment, spontaneous = values[-10:]
        require(transcript and any("ARABIC" in unicodedata.name(ch, "") and ch.isalpha() for ch in transcript)
                and 0 < float(duration) <= 60 and int(speakers) >= 1 and spontaneous.strip() in ("0", "1"),
                f"Invalid PSRB metadata for {name}")
        rows[name] = {"id": name, "text": transcript, "declared_seconds": float(duration),
                      "speakers": int(speakers), "source": source, "environment": environment,
                      "formality": formality, "accent": accents, "spontaneous": int(spontaneous)}
    require(rows.keys() == FILES, "Incomplete PSRB labels")
    return [rows[f"Files/audio_{i}.wav"] for i in range(1, 345)]


def deduplicate(rows):
    """Keep the first numeric ID only when the reference and speaker count agree."""
    by_audio = defaultdict(list)
    for row in rows:
        by_audio[row["waveform_sha256"]].append(row)
    duplicates = []
    for group in by_audio.values():
        if len(group) == 1:
            group[0]["include"] = True
            continue
        references = {normalize(row["text"], "fa") for row in group}
        speakers = {row["speakers"] for row in group}
        agreed = len(references) == len(speakers) == 1
        for index, row in enumerate(group):
            row["include"] = agreed and index == 0
        duplicates.append({"ids": [row["id"] for row in group],
                           "same_source_bytes": len({row["original_sha256"] for row in group}) == 1,
                           "same_reference": len(references) == 1, "same_speaker_count": len(speakers) == 1,
                           "kept": group[0]["id"] if agreed else None})
    return duplicates


def prepare(args, cfg):
    from huggingface_hub import snapshot_download
    from prepare_data import records

    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)
    snapshot = cache / "hf" / "datasets--PartAI--PSRB" / "snapshots" / REVISION
    if (snapshot / "Labels.csv").is_file() and all((snapshot / name).is_file() for name in FILES):
        print("Reusing the complete pinned PSRB snapshot from this session", flush=True)
    else:
        require(shutil.disk_usage(cache).free >= 2 * 1024**3, "Free at least 2 GiB for PSRB and temporary PCM")
        snapshot = Path(snapshot_download(repo_id=REPO, repo_type="dataset", revision=REVISION,
                                         cache_dir=cache / "hf", allow_patterns=["Labels.csv", "Files/*.wav"],
                                         max_workers=4, token=False))
    require(snapshot.name == REVISION, "Unexpected PSRB snapshot")
    rows = labels(snapshot / "Labels.csv")
    require({p.relative_to(snapshot).as_posix() for p in (snapshot / "Files").glob("*.wav")} == FILES,
            "PSRB WAVs differ from the labelled inventory")
    pcm_dir = cache / "pcm"
    pcm_dir.mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        pcm, facts = decode_pcm((snapshot / row["id"]).read_bytes(), max_seconds=60)
        require(abs(facts["duration"] - row["declared_seconds"]) <= 0.1 and np.any(pcm),
                f"PSRB audio or duration mismatch: {row['id']}")
        row.update(facts, eval_waveform_sha256=facts["waveform_sha256"])
        path = pcm_dir / f"{i:04d}.npy"
        if path.exists():
            require(np.array_equal(np.load(path, allow_pickle=False), pcm), "Cached PSRB PCM differs")
        else:
            np.save(path, pcm, allow_pickle=False)
        if (i + 1) % 50 == 0 or i + 1 == len(rows):
            print(f"Verified PSRB {i+1}/{len(rows)}", flush=True)

    hashes = {r["waveform_sha256"] for r in rows}
    duplicates = deduplicate(rows)
    included = [row for row in rows if row["include"]]
    print(f"PSRB | {len(rows)} files | {len(hashes)} unique waveforms | {len(included)} eligible", flush=True)
    for duplicate in duplicates:
        print("Repeated PCM:", duplicate, flush=True)
    found = discover(args.inputs)
    freeze_path = pinned_path([p for p in found["data-freeze.json"] if (p.parent.parent / "PRIVATE-train.jsonl").is_file()],
                              cfg["data_freeze_report_sha256"], "Notebook 41 data-freeze.json")
    freeze = read(freeze_path)
    train = freeze_path.parent.parent / "PRIVATE-train.jsonl"
    require(hash_file(train) == freeze["manifests"][train.name], "Frozen Train differs")
    dev = read(args.root / "panel-review.json")
    require(hash_file(args.root / MANIFEST) == dev["manifest_sha256"]
            and hash_file(args.root / "PRIVATE-dev.jsonl") == cfg["manifest_sha256"]["PRIVATE-dev.jsonl"],
            "Dev inventory changed")
    for path in (train, args.root / "PRIVATE-dev.jsonl", args.root / MANIFEST):
        require(not any(r["waveform_sha256"] in hashes or r.get("eval_waveform_sha256") in hashes
                        for r in records(path)), "Exact PSRB overlap with Train or Dev")
    manifest = args.output / "PRIVATE-psrb.json"
    write(manifest, rows)
    receipt = {"repo": REPO, "revision": REVISION, "labels_sha256": hash_file(snapshot / "Labels.csv"),
               "manifest_sha256": hash_file(manifest), "source_clips": len(rows), "unique_waveforms": len(hashes),
               "duplicate_groups": duplicates, "excluded_clips": len(rows) - len(included), "clips": len(included),
               "seconds": sum(r["duration"] for r in included),
               "speakers_per_clip": dict(Counter(r["speakers"] for r in included)),
               "original_rates": dict(Counter(r["original_sample_rate"] for r in rows)),
               "exact_pcm_overlap_train_dev": 0, "data_freeze_id": cfg["data_freeze_id"],
               "dev_panel_id": dev["panel_id"], "test_scored": False}
    write(args.output / "psrb-inputs.json", receipt)
    print("PSRB |", receipt["speakers_per_clip"], "| seconds", round(receipt["seconds"], 2), flush=True)


def without_marks(text):
    """Secondary sensitivity check for vocalization marks and punctuation."""
    return "".join(" " if unicodedata.category(c).startswith("P") else c
                   for c in text if unicodedata.category(c) != "Mn" and c != "ـ")


def evaluate(args, cfg):
    import torch
    from baseline import Frontend, environment, load_tokenizers, prediction
    from cft_baseline import Recipe, strict_load

    receipt = read(args.output / "psrb-inputs.json")
    manifest = args.output / "PRIVATE-psrb.json"
    require(receipt["revision"] == REVISION and receipt["manifest_sha256"] == hash_file(manifest)
            and receipt["data_freeze_id"] == cfg["data_freeze_id"], "PSRB inventory changed")
    rows = read(manifest)
    require(len(rows) == len(FILES) and {r["id"] for r in rows} == FILES, "Incomplete PSRB input")
    require(deduplicate(rows) == receipt["duplicate_groups"]
            and len({r["waveform_sha256"] for r in rows if r["include"]}) == receipt["clips"],
            "PSRB deduplication changed")
    policy = read(args.source / "persian_dev.json")
    pin = policy["checkpoints"]["S4"]
    report, path = checkpoints(args.inputs, cfg, {**policy, "checkpoints": {"S4": pin}})["S4"]
    runtime = environment(args.output, args.source, cfg)
    recipe = Recipe(args.icefall, cfg)
    _, tokenizer = load_tokenizers(args.root, cfg, args.source)
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["identity"] == report["identity"] and state["stage_complete"]
            and state["block"] == pin["block"] and state["step"] == pin["step"]
            and state["vocab_size"] == tokenizer.size, "Wrong S4 export")
    model = strict_load(recipe.factory(tokenizer.size, "single"), state["model"]).cuda().eval()
    features = Frontend().features(args.cache / "pcm", rows)
    details, groups, sensitivity = [], defaultdict(list), []
    start = time.monotonic()
    with torch.inference_mode():
        for row, feature in zip(rows, features, strict=True):
            if not row["include"]:
                continue
            encoded, lengths = recipe.encode(model, "single", feature.cuda())
            ids = recipe.full_search(model=model, encoder_out=encoded, encoder_out_lens=lengths)
            texts = prediction(tokenizer, ids, tokenizer.size)
            ref, hyps, _, counts = score(row["text"], texts, "fa")
            details.append({"id": row["id"], "reference": ref, "hypotheses": hyps, "counts": counts})
            groups["all"].append(counts)
            if row["speakers"] == 1:
                groups["single"].append(counts)
                for key in ("environment", "source", "formality", "spontaneous"):
                    groups[f"single/{key}/{row[key]}"].append(counts)
                sensitivity.append(score(without_marks(ref), [without_marks(h) for h in hyps], "fa")[3])
            else:
                groups["multiple"].append(counts)
            if len(details) % 25 == 0 or len(details) == receipt["clips"]:
                print(f"S4 PSRB {len(details)}/{receipt['clips']} | {time.monotonic()-start:.1f} s", flush=True)
    require(len(details) == receipt["clips"] and groups["single"] and groups["multiple"], "Incomplete PSRB evaluation")
    predictions = args.output / "PRIVATE-psrb-predictions.json"
    write(predictions, details)
    write(args.output / "psrb-review.json", {
        "inputs": receipt, "stage": "S4", "checkpoint": pin, "tokenizer_sha256": cfg["tokenizer_sha256"],
        "decoder": "single recognizer, Icefall greedy_search_batch", "icefall_revision": cfg["icefall_revision"],
        "scoring": "cft_metrics.score, fa, original references", "primary": "single",
        "groups": {key: aggregate(values) for key, values in groups.items()},
        "single_without_diacritics_and_punctuation": aggregate(sensitivity),
        "limitations": "All and multiple are diagnostic only. Speaker count does not establish overlap. "
                       "No speaker identity or re-encoded duplicate exclusion across corpora.",
        "predictions_sha256": hash_file(predictions), "source_sha256": hash_file(Path(__file__)),
        "runtime": runtime, "seconds": time.monotonic()-start, "test_scored": False})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=("prepare", "evaluate"), required=True)
    for name in ("root", "inputs", "source", "cache", "output", "icefall"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = read(args.source / "baseline.json")
    if args.action == "prepare":
        prepare(args, cfg)
    else:
        evaluate(args, cfg)


if __name__ == "__main__":
    main()
