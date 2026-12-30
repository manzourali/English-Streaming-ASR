"""Build and stage verified audio for a frozen CFT plan."""

import argparse
import hashlib
import json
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
    require(plan["sample_rate"] == data.SAMPLE_RATE and data.matches_plan(plan, policy, args),
            "Different stage, mix, budget or renderer")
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
            and receipt.get("storage", "pcm.bin") in ("pcm.bin", "pcm.flac"), "PCM receipt differs")
    if receipt.get("storage", "pcm.bin") == "pcm.bin":
        require((folder / "pcm.bin").stat().st_size == 2 * block["samples"], "PCM size mismatch")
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
    require(matches, "Prepare or attach a matching plan/stage1-plan.json")
    plan_path = sorted(matches)[0]
    plan = checked_plan(plan_path, args, policy)
    require(args.cache == args.root / "pcm", "The portable cache must be stored under pcm/")
    require(len(set(args.blocks)) == len(args.blocks) and 1 <= len(args.blocks) <= 18,
            "Select one to eighteen distinct blocks")
    blocks = [block_info(plan, n) for n in args.blocks]
    output = args.cache
    output.mkdir(exist_ok=True)
    total_bytes = sum(2 * b["samples"] for b in blocks)
    required = sum(2 * b["samples"] for b in blocks if not (output / f"block-{b['number']:04d}").exists())
    reserve = policy["reserve_gib"] * data.GIB
    free = shutil.disk_usage(output).free
    print(f"Raw PCM plus reserve: {(required+reserve)/data.GIB:.2f} GiB | Free: {free/data.GIB:.2f} GiB", flush=True)
    require(free >= reserve + (0 if args.compress else required),
            "Insufficient free space. Use lossless compression or request fewer blocks.")
    if args.compress:
        print("Lossless FLAC | actual storage depends on audio | enforcing disk reserve", flush=True)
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
            data.render(SimpleNamespace(root=work, cache=output, block=n, compress=args.compress), policy, base)
            receipt = verify_index(folder, plan, block, checked_rows(work / "plan", block))
            stored = folder / receipt["storage"]
            summaries.append({"block": n, "clips": block["clips"], "hours": block["samples"]/data.SAMPLE_RATE/3600,
                              "samples_by_category": block["samples_by_category"], "bytes": 2*block["samples"],
                              "storage": stored.name, "stored_bytes": stored.stat().st_size, "stored_sha256": hash_file(stored),
                              "block_sha256": block["sha256"], "cache_sha256": hash_file(folder / "cache.json"),
                              "pcm_sha256": receipt["pcm_sha256"], "cpu_render_seconds": receipt["seconds"]})
    report = {"stage": plan["stage"], "plan_id": plan["plan_id"], "format": "mono PCM16 little-endian 16000 Hz",
              "source_sha256": source_hashes(args.source), "blocks": summaries, "total_bytes": total_bytes,
              "stored_bytes": sum(item["stored_bytes"] for item in summaries),
              "noise_manifest_sha256": base["manifest_sha256"]["PRIVATE-noise.jsonl"], "test_read": False,
              "elapsed_seconds": time.monotonic()-start}
    report["cache_id"] = canonical_hash(report)
    write(args.root / "pcm-cache-review.json", report)
    print(f"Verified blocks {args.blocks} | {report['elapsed_seconds']:.1f} s | {args.root / 'pcm-cache-review.json'}", flush=True)


def mounted_entries(args, plan, numbers, *, allow_missing=False):
    candidates = ([Path(args.override)] if args.override else
                  data.discover_named(args.inputs, ("pcm-cache-review.json",))["pcm-cache-review.json"])
    entries = {}
    expected_sources = source_hashes(args.source)
    # Existing Notebook 45 outputs predate the optional GPU-side fallback.
    accepted = [expected_sources, {**expected_sources,
                "stage1_pcm.py": "c5a219ffe7ca53324e6ca9dd42a528d68c7580b1af8fcafe253cd603d212cf69"}]
    if plan["stage"] == "S1" and plan["planner_sha256"] == data.LEGACY_S1_PLANNER:
        accepted.append({**expected_sources, "stage1_data.py": data.LEGACY_S1_PLANNER,
                         "stage1_pcm.py": "b0dd4024c4fd5468d741b24cc4dd05e29d484c0b2c072cbf779b9b65123501f8"})
    if plan["stage"] in ("S1", "S2", "S3") and plan["planner_sha256"] == data.PRE_SUPPLEMENT_PLANNER:
        accepted.append({**expected_sources, "stage1_data.py": data.PRE_SUPPLEMENT_PLANNER,
                         "stage1_pcm.py": "e0e26f0730462267b46f6ffef079ea07e24e907374df679aa17dcc97ae95d519"})
    if plan["stage"] == "S4" and plan["planner_sha256"] == data.S4_PLANNER:
        for pcm_hash in ("c5a219ffe7ca53324e6ca9dd42a528d68c7580b1af8fcafe253cd603d212cf69",
                         "95ab99d1f16dcd513c73e663e0aa27d4f7d9aadc69612d09f579d00d40aa6f9e"):
            accepted.append({**expected_sources, "stage1_data.py": data.S4_PLANNER, "stage1_pcm.py": pcm_hash})
    if plan["stage"] == "S5" and plan["planner_sha256"] == data.S5_PLANNER:
        accepted.append({**expected_sources, "stage1_data.py": data.S5_PLANNER,
                         "stage1_pcm.py": "06c8435336bf2d128588c4efcc6bb5bd82312faeeed417f60a62474ac9b9f38c"})
    if plan["stage"] == "S6" and plan["planner_sha256"] == data.S6_PLANNER:
        accepted.append({**expected_sources, "stage1_data.py": data.S6_PLANNER,
                         "stage1_pcm.py": "d5842f4c466edb1a8ff523f606eda4344dae2d6bec4336734b085c334e9b0538"})
    for path in sorted(candidates):
        report = read(path)
        if report["plan_id"] != plan["plan_id"]:
            continue
        require(report["cache_id"] == canonical_hash({k: v for k, v in report.items() if k != "cache_id"})
                and report["stage"] == plan["stage"] and report["source_sha256"] in accepted
                and report["format"] == "mono PCM16 little-endian 16000 Hz" and not report["test_read"],
                "Cache report or rendering source differs")
        for item in report["blocks"]:
            n = item["block"]
            if n not in numbers:
                continue
            folder = path.parent / "pcm" / f"block-{n:04d}"
            block = block_info(plan, n)
            require(item["block_sha256"] == block["sha256"] and item["bytes"] == block["samples"] * 2,
                    f"Mounted plan differs at block {n}")
            filename = item.get("storage", "pcm.bin")
            require(filename in ("pcm.bin", "pcm.flac"), f"Unexpected cache format for block {n}")
            if not (folder / "cache.json").is_file() or not (folder / filename).is_file():
                if allow_missing:
                    print(f"Block {n}: mounted cache files missing in {path.parent}", flush=True)
                    continue
                raise ValueError(f"Missing mounted cache files for block {n}")
            require((folder / filename).stat().st_size == item.get("stored_bytes", item["bytes"]),
                    f"Incorrect mounted audio size for block {n}")
            if n in entries:
                require(entries[n][1]["pcm_sha256"] == item["pcm_sha256"]
                        and entries[n][1]["block_sha256"] == item["block_sha256"],
                        "Conflicting cache receipts. Set PCM_REPORT_OVERRIDE.")
                continue
            entries[n] = (folder, item, report["cache_id"])
    if not allow_missing:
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
    require(1 <= args.count <= 10 and numbers, "Standalone staging supports one to ten blocks. For longer runs use Notebook 44.")
    entries = mounted_entries(args, plan, numbers)
    for n in numbers:
        stage_block(args, policy, plan, n, entries)


def stage_block(args, policy, plan, n, entries):
    timings = args.root / "pcm-read"
    timings.mkdir(exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    folder, item, cache_id = entries[n]
    block = block_info(plan, n)
    rows = checked_rows(args.root / "plan", block)
    local = args.cache / folder.name
    timing = timings / f"block-{n:04d}.json"
    tick = time.monotonic()
    require(hash_file(folder / "cache.json") == item["cache_sha256"], "Mounted cache index SHA differs")
    receipt = verify_index(folder, plan, block, rows)
    require(receipt.get("storage", "pcm.bin") == item.get("storage", "pcm.bin"), "Cache storage differs")
    require(item["block_sha256"] == block["sha256"] and item["bytes"] == block["samples"]*2
            and item["pcm_sha256"] == receipt["pcm_sha256"], "Mounted cache differs from the selected block")
    if local.exists():
        require(timing.is_file() and read(timing)["cache_id"] == cache_id
                and hash_file(local / "cache.json") == item["cache_sha256"]
                and hash_file(local / "pcm.bin") == item["pcm_sha256"], "Existing local cache differs")
        print(f"Block {n}: reused previously staged PCM and original timing", flush=True)
        return
    require(shutil.disk_usage(args.cache).free >= item["bytes"] + policy["reserve_gib"]*data.GIB,
            "Insufficient temporary disk for verified cache staging")
    print(f"Reading mounted block {n} | {item['bytes']/1e9:.2f} GB", flush=True)
    with tempfile.TemporaryDirectory(prefix="pcm-stage-", dir=args.cache) as tmp:
        pending = Path(tmp) / folder.name
        pending.mkdir()
        checked_copy(folder / "cache.json", pending / "cache.json", item["cache_sha256"])
        sha = hashlib.sha256()
        copy_start = time.monotonic()
        with (pending / "pcm.bin").open("wb") as target:
            for chunk in data.pcm_chunks(folder / item.get("storage", "pcm.bin")):
                require(target.tell() + len(chunk) <= item["bytes"], "Decoded PCM exceeds planned length")
                target.write(chunk)
                sha.update(chunk)
        copy_seconds = time.monotonic() - copy_start
        require(sha.hexdigest() == item["pcm_sha256"] and (pending / "pcm.bin").stat().st_size == item["bytes"],
                "PCM transfer digest or size mismatch")
        pending.rename(local)
    elapsed = time.monotonic()-tick
    write(timing, {"block": n, "plan_id": plan["plan_id"], "cache_id": cache_id, "pcm_sha256": item["pcm_sha256"],
                   "bytes": item["bytes"], "storage": item.get("storage", "pcm.bin"),
                   "stored_bytes": item.get("stored_bytes", item["bytes"]), "cpu_render_seconds": item["cpu_render_seconds"],
                   "copy_and_hash_seconds": copy_seconds, "staging_seconds": elapsed,
                   "transfer_mib_per_second": item["bytes"]/1024**2/copy_seconds})
    print(f"Block {n}: verified mounted cache in {elapsed:.2f} s | copy + SHA-256 {copy_seconds:.2f} s", flush=True)


def summarize(args):
    progress = read(args.root / "stage1-progress.json")
    blocks = []
    rendered = []
    for entry in progress["history"]:
        if entry.get("pcm_origin") == "rendered":
            rendered.append({"block": entry["block"], "pcm_sha256": entry["pcm_sha256"],
                             "total_gpu_session_preparation_seconds": entry["render_seconds"],
                             "training_seconds": entry["train_seconds"],
                             "validation_seconds": entry["validation"]["seconds"]})
            continue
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
    if not blocks and not rendered:
        return
    first = min(item["block"] for item in blocks + rendered)
    write(args.root / "stage1-pcm-read.json", {"stage": progress["identity"]["stage"], "plan_id": progress["plan_id"], "blocks": blocks,
          "rendered_in_session": rendered,
          "progress_sha256": hash_file(args.root / "stage1-progress.json"),
          "previous_block_preparation_seconds": {str(e["block"]): e["render_seconds"] for e in progress["history"]
                                            if not (args.root / "pcm-read" / f"block-{e['block']:04d}.json").exists()
                                            and e["block"] < first}})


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
    parser.add_argument("--stage", default="S1")
    parser.add_argument("--mix", type=json.loads, default=None)
    parser.add_argument("--stage-hours", type=float, default=500)
    parser.add_argument("--block-hours", type=float, default=10)
    parser.add_argument("--compress", action="store_true")
    args = parser.parse_args()
    policy, base = data.stage_policy(args.source, args.stage, args.mix), read(args.source / "baseline.json")
    require(hash_file(args.source / "baseline.json") == policy["baseline_config_sha256"], "Baseline config differs")
    if args.action == "build":
        build(args, policy, base)
    elif args.action == "stage":
        stage(args, policy)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
