"""Build and stage verified PCM for the existing CFT Stage 1 plan."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace

import stage1_data as data
from baseline_data import canonical_hash, checked_copy, discover, hash_file, locate_shards, pinned_path, read, read_rows, require, write
from cft_mounted_audio import locate_dataset


def source_hashes(source):
    names = ("stage1_pcm.py", "stage1_data.py", "baseline_data.py", "cft_audio.py",
             "cft_mounted_audio.py", "cft_assembly_audio.py", "requirements-data.txt")
    return {name: hash_file(source / name) for name in names}


def checked_plan(path, args, policy):
    plan = read(path)
    require(plan["plan_id"] == args.plan_id == canonical_hash({k: v for k, v in plan.items() if k != "plan_id"}),
            "Stage 1 plan ID mismatch")
    require(plan["stage"] == "S1" and plan["sample_rate"] == data.SAMPLE_RATE
            and plan["policy_sha256"] == hash_file(args.source / "stage1.json")
            and plan["planner_sha256"] == hash_file(args.source / "stage1_data.py")
            and plan["train_manifest_sha256"] == policy["train_manifest_sha256"]
            and not plan["test_read"], "Different Stage 1 plan or renderer")
    return plan


def block_info(plan, number):
    require(1 <= number <= len(plan["blocks"]), "Block outside the frozen schedule")
    block = plan["blocks"][number - 1]
    require(block["number"] == number and block["file"] == f"PRIVATE-blocks/block-{number:04d}.jsonl",
            "Unexpected block manifest path")
    return block


def checked_rows(folder, block):
    path = folder / block["file"]
    require(hash_file(path) == block["sha256"], "Block manifest digest mismatch")
    rows = read_rows(path)
    require(len(rows) == block["clips"] and all(r["split"] == "train" for r in rows)
            and sum(r["num_samples"] for r in rows) == block["samples"], "Unexpected Train block inventory")
    return rows


def verify_index(folder, plan, block, rows):
    receipt = read(folder / "cache.json")
    index = receipt["index"]
    require(receipt["plan_id"] == plan["plan_id"] and receipt["block_sha256"] == block["sha256"]
            and receipt["samples"] == block["samples"] and len(index) == len(rows)
            and (folder / "pcm.bin").stat().st_size == 2 * block["samples"], "PCM receipt or size mismatch")
    for item, row in zip(index, rows, strict=True):
        require(item["id"] == row["id"] and item["samples"] == row["num_samples"]
                and (row["condition"] == "synthetic" or item["sha256"] == row["waveform_sha256"]),
                "PCM index does not match the frozen Train row")
    cursor = 0
    for item in sorted(index, key=lambda x: x["offset"]):
        require(item["offset"] == cursor and item["samples"] > 0, "PCM index has gaps or overlaps")
        cursor += item["samples"]
    require(cursor == block["samples"], "PCM sample coverage differs")
    return receipt


def build(args, policy, base):
    start = time.monotonic()
    paths = ([Path(args.override)] if args.override else
             data.discover_named(args.inputs, ("stage1-plan.json",))["stage1-plan.json"])
    matches = [p for p in paths if p.is_file() and read(p).get("plan_id") == args.plan_id]
    require(matches, "Attach Notebook 44 with its original plan/stage1-plan.json")
    plan_path = sorted(matches)[0]
    plan = checked_plan(plan_path, args, policy)
    require(args.cache == args.root / "pcm", "The portable cache must be stored under pcm/")
    require(len(set(args.blocks)) == len(args.blocks) and 1 <= len(args.blocks) <= 10,
            "Select one to ten distinct blocks")
    blocks = [block_info(plan, n) for n in args.blocks]
    output = args.cache
    output.mkdir(exist_ok=True)
    total_bytes = sum(2 * b["samples"] for b in blocks)
    required = sum(2 * b["samples"] for b in blocks if not (output / f"block-{b['number']:04d}").exists())
    require(shutil.disk_usage(output).free >= required + policy["reserve_gib"] * data.GIB,
            "Insufficient free disk for the PCM blocks and reserve")
    print(f"Plan {plan['plan_id']} | blocks {args.blocks} | {total_bytes/1e9:.2f} GB of PCM", flush=True)
    found = discover(args.inputs)
    noise_path = pinned_path([p.parent / "PRIVATE-noise.jsonl" for p in found["data-freeze.json"]],
                             base["manifest_sha256"]["PRIVATE-noise.jsonl"], "Notebook 41 MUSAN manifest")
    noise = {r["id"]: r for r in read_rows(noise_path) if r["split"] == "train"}
    libri = locate_dataset(args.inputs, "victorling/librispeech-clean", args.libri_override)
    summaries = []
    with tempfile.TemporaryDirectory(prefix="stage1-pcm-plan-") as temp:
        work = Path(temp)
        checked_copy(plan_path, work / "plan/stage1-plan.json", hash_file(plan_path))
        needed = set()
        for block in blocks:
            path = block["file"]
            checked_copy(plan_path.parent / path, work / "plan" / path, block["sha256"])
            for row in checked_rows(work / "plan", block):
                if row.get("storage") != "mounted_flac":
                    needed.add(row["shard_id"])
                if row["condition"] == "synthetic":
                    needed.add(noise[row["noise_recipe"]["noise_id"]]["shard_id"])
        shards = locate_shards(found, base, needed)
        write(work / "PRIVATE-stage1-locations.json", {"plan_id": plan["plan_id"], "shards": {k: str(v) for k, v in shards.items()},
                                                       "libri": str(libri), "noise_manifest": str(noise_path)})
        for block in blocks:
            n = block["number"]
            folder = output / f"block-{n:04d}"
            print(f"Preparing block {n} | {block['clips']:,} clips", flush=True)
            data.render(SimpleNamespace(root=work, cache=output, block=n), policy, base)
            receipt = verify_index(folder, plan, block, checked_rows(work / "plan", block))
            require(hash_file(folder / "pcm.bin") == receipt["pcm_sha256"], "Rendered PCM digest mismatch")
            summaries.append({"block": n, "clips": block["clips"], "hours": block["samples"]/data.SAMPLE_RATE/3600,
                              "samples_by_category": block["samples_by_category"], "bytes": 2*block["samples"],
                              "block_sha256": block["sha256"], "cache_sha256": hash_file(folder / "cache.json"),
                              "pcm_sha256": receipt["pcm_sha256"], "cpu_render_seconds": receipt["seconds"]})
    report = {"stage": "S1", "plan_id": plan["plan_id"], "format": "mono PCM16 little-endian 16000 Hz",
              "source_sha256": source_hashes(args.source), "blocks": summaries, "total_bytes": total_bytes,
              "noise_manifest_sha256": base["manifest_sha256"]["PRIVATE-noise.jsonl"], "test_read": False,
              "elapsed_seconds": time.monotonic()-start}
    report["cache_id"] = canonical_hash(report)
    write(args.root / "pcm-cache-review.json", report)
    print(f"Verified blocks {args.blocks} | {report['elapsed_seconds']:.1f} s | {args.root / 'pcm-cache-review.json'}", flush=True)


def mounted_entries(args, plan, numbers):
    candidates = ([Path(args.override)] if args.override else
                  data.discover_named(args.inputs, ("pcm-cache-review.json",))["pcm-cache-review.json"])
    entries = {}
    for path in sorted(candidates):
        report = read(path)
        if report["plan_id"] != plan["plan_id"]:
            continue
        require(report["cache_id"] == canonical_hash({k: v for k, v in report.items() if k != "cache_id"})
                and report["source_sha256"] == source_hashes(args.source)
                and report["format"] == "mono PCM16 little-endian 16000 Hz" and not report["test_read"],
                "Cache report or rendering source differs")
        for item in report["blocks"]:
            n = item["block"]
            if n not in numbers:
                continue
            if n in entries:
                require(entries[n][1] == item, "Conflicting cache receipts. Set PCM_REPORT_OVERRIDE.")
            entries[n] = (path.parent / "pcm" / f"block-{n:04d}", item, report["cache_id"])
    require(set(entries) == set(numbers), f"Missing mounted cache for blocks {sorted(set(numbers)-entries.keys())}. Attach Notebook 45.")
    return entries


def stage(args, policy):
    plan = checked_plan(args.root / "plan/stage1-plan.json", args, policy)
    progress = read(args.root / "stage1-progress.json")
    require(progress["plan_id"] == plan["plan_id"] and progress["latest"]["block"] == progress["completed_blocks"]
            and progress["latest"]["step"] == progress["optimizer_steps"], "Resume cursor differs")
    start = progress["completed_blocks"] + 1
    print(f"Resume block {start-1} | update {progress['optimizer_steps']:,} | staging from block {start}", flush=True)
    numbers = list(range(start, min(start + args.count, len(plan["blocks"]) + 1)))
    require(1 <= args.count <= 10 and numbers, "Choose one to ten remaining blocks")
    entries = mounted_entries(args, plan, numbers)
    timings = args.root / "pcm-read"
    timings.mkdir(exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    for n in numbers:
        folder, item, cache_id = entries[n]
        block = block_info(plan, n)
        rows = checked_rows(args.root / "plan", block)
        local = args.cache / folder.name
        timing = timings / f"block-{n:04d}.json"
        tick = time.monotonic()
        require(hash_file(folder / "cache.json") == item["cache_sha256"], "Mounted cache index SHA differs")
        receipt = verify_index(folder, plan, block, rows)
        require(item["block_sha256"] == block["sha256"] and item["bytes"] == block["samples"]*2
                and item["pcm_sha256"] == receipt["pcm_sha256"], "Mounted cache differs from the selected block")
        if local.exists():
            require(timing.is_file() and read(timing)["cache_id"] == cache_id
                    and hash_file(local / "cache.json") == item["cache_sha256"]
                    and hash_file(local / "pcm.bin") == item["pcm_sha256"], "Existing local cache differs")
            print(f"Block {n}: reused previously staged PCM and original timing", flush=True)
            continue
        require(shutil.disk_usage(args.cache).free >= item["bytes"] + policy["reserve_gib"]*data.GIB,
                "Insufficient temporary disk for verified cache staging")
        print(f"Reading mounted block {n} | {item['bytes']/1e9:.2f} GB", flush=True)
        with tempfile.TemporaryDirectory(prefix="pcm-stage-", dir=args.cache) as tmp:
            pending = Path(tmp) / folder.name
            pending.mkdir()
            checked_copy(folder / "cache.json", pending / "cache.json", item["cache_sha256"])
            sha = hashlib.sha256()
            copy_start = time.monotonic()
            with (folder / "pcm.bin").open("rb") as src, (pending / "pcm.bin").open("wb") as target:
                while chunk := src.read(8*1024**2):
                    target.write(chunk)
                    sha.update(chunk)
            copy_seconds = time.monotonic() - copy_start
            require(sha.hexdigest() == item["pcm_sha256"] and (pending / "pcm.bin").stat().st_size == item["bytes"],
                    "PCM transfer digest or size mismatch")
            pending.rename(local)
        elapsed = time.monotonic()-tick
        write(timing, {"block": n, "plan_id": plan["plan_id"], "cache_id": cache_id, "pcm_sha256": item["pcm_sha256"],
                       "bytes": item["bytes"], "cpu_render_seconds": item["cpu_render_seconds"],
                       "copy_and_hash_seconds": copy_seconds, "staging_seconds": elapsed,
                       "transfer_mib_per_second": item["bytes"]/1024**2/copy_seconds})
        print(f"Block {n}: verified mounted cache in {elapsed:.2f} s | copy + SHA-256 {copy_seconds:.2f} s", flush=True)


def summarize(args):
    progress = read(args.root / "stage1-progress.json")
    blocks = []
    for entry in progress["history"]:
        path = args.root / "pcm-read" / f"block-{entry['block']:04d}.json"
        if not path.is_file():
            continue
        timing = read(path)
        require(timing["block"] == entry["block"] and timing["plan_id"] == progress["plan_id"]
                and timing["pcm_sha256"] == entry["pcm_sha256"],
                "Training used different PCM from the measured transfer")
        overhead = timing["staging_seconds"] + entry["render_seconds"]
        blocks.append({**timing, "local_recheck_and_batch_setup_seconds": entry["render_seconds"],
                       "total_gpu_session_preparation_seconds": overhead, "training_seconds": entry["train_seconds"],
                       "validation_seconds": entry["validation"]["seconds"]})
        print(f"Block {entry['block']} | CPU render {timing['cpu_render_seconds']:.1f} s | "
              f"GPU session preparation {overhead:.1f} s | training {entry['train_seconds']:.1f} s", flush=True)
    require(blocks, "No completed cached blocks in this run")
    write(args.root / "stage1-pcm-read.json", {"plan_id": progress["plan_id"], "blocks": blocks,
          "progress_sha256": hash_file(args.root / "stage1-progress.json"),
          "previous_block_preparation_seconds": {str(e["block"]): e["render_seconds"] for e in progress["history"]
                                            if not (args.root / "pcm-read" / f"block-{e['block']:04d}.json").exists()
                                            and e["block"] < blocks[0]["block"]}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("build", "stage", "summarize"), required=True)
    for name in ("root", "inputs", "source", "cache"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--plan-id", required=True)
    parser.add_argument("--override", default="")
    parser.add_argument("--libri-override", default="")
    parser.add_argument("--blocks", nargs="+", type=int, default=[4, 5])
    parser.add_argument("--count", type=int, default=2)
    args = parser.parse_args()
    policy, base = read(args.source / "stage1.json"), read(args.source / "baseline.json")
    require(hash_file(args.source / "baseline.json") == policy["baseline_config_sha256"], "Baseline config differs")
    if args.action == "build":
        build(args, policy, base)
    elif args.action == "stage":
        stage(args, policy)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
