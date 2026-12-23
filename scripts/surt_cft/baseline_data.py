"""Resolve frozen CFT Dev inputs and reproduce exactly their audited PCM."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import zipfile

import numpy as np
import soundfile as sf

from cft_assembly_audio import AssemblyAudioReader
from cft_mounted_audio import locate_dataset


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def hash_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    os.replace(tmp, path)


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def discover(inputs):
    wanted = {"data-freeze.json", "tokenizer-review.json", "tokenizer.json", "bilingual-surt-tokenizer.zip",
              "cft-plan.json", "assembly-review.json"}
    found = {name: [] for name in wanted}
    for parent, directories, files in os.walk(inputs):
        directories[:] = sorted(d for d in directories if d not in {
            "shards", "cv27-shards", "LibriSpeech", "clips", "source", "logs", "review-batches",
            "PRIVATE-previews", "decisions", "PRIVATE-pcm", "train-clean-100", "train-clean-360",
            "dev-clean", "test-clean"})
        for name in wanted.intersection(files):
            found[name].append(Path(parent) / name)
    return found


def pinned_path(paths, expected, description):
    for path in sorted(paths):
        if path.is_file() and hash_file(path) == expected:
            return path
    raise FileNotFoundError(f"Attach the pinned {description} or set its exact path override")


def checked_copy(source, target, expected):
    require(hash_file(source) == expected, f"Input checksum mismatch: {source.name}")
    if target.exists():
        require(hash_file(target) == expected, f"Preserved output differs: {target.name}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def tokenizer_artifact(root, found, cfg, override):
    """Accept the exact ZIP or a Kaggle-unpacked copy verified member by member."""
    destination = root / "tokenizer"
    report_path = root / "tokenizer-review.json"
    if override:
        candidate = Path(override)
        require(candidate.exists(), "TOKENIZER_OVERRIDE does not exist")
        archives = [candidate] if candidate.is_file() else []
        directories = [candidate / "tokenizer.json", candidate / "tokenizer/tokenizer.json"] if candidate.is_dir() else []
        report_candidates = [candidate / "tokenizer-review.json", candidate.parent / "tokenizer-review.json"] if candidate.is_dir() else []
    else:
        archives = found["bilingual-surt-tokenizer.zip"]
        directories = found["tokenizer.json"]
        report_candidates = found["tokenizer-review.json"]
    bundle = next((p for p in archives if p.is_file() and hash_file(p) == cfg["tokenizer_zip_sha256"]), None)
    if bundle:
        with zipfile.ZipFile(bundle) as archive:
            require(len(archive.namelist()) == len(set(archive.namelist())) and archive.testzip() is None,
                    "Invalid tokenizer ZIP")
            with tempfile.TemporaryDirectory() as temporary:
                for member in archive.namelist():
                    path = Path(member)
                    require(not path.is_absolute() and ".." not in path.parts, "Unsafe tokenizer ZIP member")
                archive.extractall(temporary)
                folder = Path(temporary)
                copy_tokenizer(folder / "tokenizer", destination, folder / "tokenizer-review.json", report_path, cfg)
        return "pinned_zip"
    metadata = pinned_path(directories, cfg["tokenizer_sha256"], "Notebook 42 tokenizer artifact")
    report = pinned_path(report_candidates, cfg["tokenizer_report_sha256"], "Notebook 42 tokenizer-review.json")
    copy_tokenizer(metadata.parent, destination, report, report_path, cfg)
    return "verified_extracted_members"


def copy_tokenizer(source, dest, report, dest_report, cfg):
    checked_copy(report, dest_report, cfg["tokenizer_report_sha256"])
    receipt = read(dest_report)
    require(receipt["technical_tokenizer_passed"] and receipt["data_freeze_id"] == cfg["data_freeze_id"]
            and receipt["vocabulary_size"] == cfg["vocab_sizes"]["A0+"]
            and receipt["tokenizer_sha256"] == cfg["tokenizer_sha256"], "Tokenizer report mismatch")
    checked_copy(source / "tokenizer.json", dest / "tokenizer.json", cfg["tokenizer_sha256"])
    for name, digest in read(dest / "tokenizer.json")["files"].items():
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts, "Unsafe tokenizer artifact member")
        checked_copy(source / path, dest / path, digest)
    for name, digest in cfg["english_assets_sha256"].items():
        require(hash_file(dest / "english" / name) == digest, "Original English asset altered")


def locate_shards(found, cfg, needed):
    """Resolve only Dev/noise shards, avoiding a second corpus-wide audio scan."""
    roots = []
    for path in found["cft-plan.json"]:
        plan = read(path)
        if plan.get("plan_id") not in cfg["upstream_plans"].values():
            continue
        require(canonical_hash({k: v for k, v in plan.items() if k != "plan_id"})[:24] == plan["plan_id"],
                "Prepared plan checksum mismatch")
        require(cfg["upstream_plans"].get(plan["group"]) == plan["plan_id"], "Unexpected prepared group")
        roots.append((path.parent / "shards", {t["task_id"]: t for t in plan["tasks"]}, plan))
    for path in found["assembly-review.json"]:
        if hash_file(path) == cfg["assembly_report_sha256"]:
            report = read(path)
            roots.append((path.parent.parent / "cv27-shards", None, canonical_hash(report["cv27_inventory"])))
    # Some prepared outputs are split across several notebook versions. The final
    # CV assembly receipt pins the inventory; other parts can supply its shards.
    shards = {}
    for shard in sorted(needed):
        for directory, tasks, plan in roots:
            folder = directory / shard
            receipt_path = folder / "receipt.json"
            if not receipt_path.is_file():
                continue
            receipt = read(receipt_path)
            if tasks is None:
                require(receipt.get("inventory_sha256") == plan and receipt.get("shard_id") == shard,
                        "Unexpected CV27 shard receipt")
            else:
                require(shard in tasks and receipt["task"] == tasks[shard]
                        and receipt["policy_sha256"] == plan["config_sha256"]
                        and receipt["code_sha256"] == plan["code_sha256"], "Unexpected prepared shard receipt")
            # Exact selected audio bytes and PCM are validated by the reader.
            # Do not checksum every unused clip or enumerate unrelated shards.
            archive = folder / "audio.tar"
            if archive.is_file():
                require(archive.stat().st_size == receipt["files"]["audio.tar"]["bytes"], "Prepared archive size mismatch")
            shards[shard] = folder
            break
    require(set(shards) == needed, f"Attach all required prepared outputs. Missing Dev/noise shards: {sorted(needed - shards.keys())}")
    return shards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "config", "cache"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("freeze-override", "tokenizer-override", "libri-override"):
        parser.add_argument(f"--{name}", default="")
    args = parser.parse_args()
    root, cfg = args.root, read(args.config)
    start = time.monotonic()
    found = discover(args.inputs)
    freeze_path = pinned_path([Path(args.freeze_override)] if args.freeze_override else found["data-freeze.json"],
                              cfg["data_freeze_report_sha256"], "Notebook 41 data-freeze.json")
    freeze = read(freeze_path)
    require(freeze["data_freeze_id"] == cfg["data_freeze_id"] and freeze["global_split_frozen"]
            and freeze["known_exact_identity_splits_disjoint"] and not freeze["test_scored"], "Unexpected data freeze")
    for name, expected in cfg["manifest_sha256"].items():
        require(freeze["manifests"][name] == expected, "Manifest pin differs from the frozen report")
        require(hash_file(freeze_path.parent / name) == expected, f"Frozen file differs: {name}")
    checked_copy(freeze_path.parent / "PRIVATE-dev.jsonl", root / "PRIVATE-dev.jsonl", cfg["manifest_sha256"]["PRIVATE-dev.jsonl"])
    checked_copy(freeze_path, root / "data-freeze.json", cfg["data_freeze_report_sha256"])
    rows = read_rows(root / "PRIVATE-dev.jsonl")
    require(Counter(row["group"] for row in rows) == dict.fromkeys(cfg["groups"], cfg["dev_per_group"])
            and len({row["id"] for row in rows}) == len(rows) and all(row["split"] == "dev" for row in rows),
            "Frozen Dev inventory differs")
    noise_rows = read_rows(freeze_path.parent / "PRIVATE-noise.jsonl")
    noise = {row["id"]: row for row in noise_rows if row["split"] == "dev"}
    used_noise = {row["noise_recipe"]["noise_id"] for row in rows if row["condition"] == "synthetic"}
    require(used_noise <= noise.keys(), "A Dev noise assignment is absent")
    needed = {row["shard_id"] for row in rows + [noise[i] for i in used_noise] if row.get("storage") != "mounted_flac"}
    shards = locate_shards(found, cfg, needed)
    libri = locate_dataset(args.inputs, "victorling/librispeech-clean", args.libri_override)
    reader = AssemblyAudioReader(shards, {"victorling/librispeech-clean": libri})
    mode = tokenizer_artifact(root, found, cfg, args.tokenizer_override)
    args.cache.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(args.cache).free >= (cfg["reserve_gib"] * 1024**3 + sum(row["num_samples"] * 2 for row in rows)),
            "Insufficient free space for the small Dev PCM cache")
    for index, row in enumerate(rows):
        require(canonical_hash([row["language"], row["text_normalized"]]) == row["reference_sha256"],
                "Frozen reference hash mismatch")
        path = args.cache / f"{index:04d}.npy"
        if path.is_file():
            pcm = np.load(path, allow_pickle=False)
        else:
            pcm, evidence = reader.render(row, noise)
            if evidence is not None:
                require(abs(evidence["measured_snr_db"] - row["noise_recipe"]["snr_db"]) < 1e-6,
                        "Synthetic Dev SNR differs")
        require(pcm.ndim == 1 and pcm.dtype == np.dtype("<i2") and len(pcm) == row["num_samples"]
                and hashlib.sha256(pcm.tobytes()).hexdigest() == row["eval_waveform_sha256"],
                f"Frozen Dev waveform mismatch at index {index}")
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=args.cache, delete=False) as stream:
                tmp = Path(stream.name)
                np.save(stream, pcm, allow_pickle=False)
            tmp.rename(path)
        if (index + 1) % 8 == 0:
            print(f"Verified Dev PCM {index+1}/{len(rows)} | {row['group']} | {time.monotonic()-start:.1f} s", flush=True)
    write(root / "inputs-review.json", {"data_freeze_id": cfg["data_freeze_id"], "manifest_sha256": cfg["manifest_sha256"],
          "tokenizer_sha256": cfg["tokenizer_sha256"], "tokenizer_input": mode, "dev_clips": len(rows),
          "groups": dict(Counter(row["group"] for row in rows)), "shards_used": len(shards),
          "waveforms_verified": len(rows), "sample_rate": 16000, "pcm_bytes": sum(row["num_samples"] * 2 for row in rows),
          "audio_versions": {"numpy": np.__version__, "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__},
          "test_read": False, "elapsed_seconds": time.monotonic()-start})
    print("All 256 frozen Dev waveforms and the bilingual tokenizer are verified", flush=True)


if __name__ == "__main__":
    main()
