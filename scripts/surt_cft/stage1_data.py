"""Freeze a duration-balanced CFT Stage 1 plan and render only one training block."""

import argparse
from collections import Counter, OrderedDict, defaultdict, deque
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from baseline_data import canonical_hash, checked_copy, discover, hash_file, locate_shards, pinned_path, read, read_rows, require, write
from cft_assembly_audio import AssemblyAudioReader
from cft_audio import SAMPLE_RATE, digest, render_noise
from cft_mounted_audio import locate_dataset

GIB = 1024**3


def discover_named(inputs, names):
    found = {name: [] for name in names}
    for parent, directories, files in os.walk(inputs):
        directories[:] = sorted(d for d in directories if d not in {
            "shards", "cv27-shards", "LibriSpeech", "clips", "source", "logs", "review-batches", "decisions",
            "PRIVATE-previews", "train-clean-100", "train-clean-360", "dev-clean", "test-clean", "PRIVATE-blocks"})
        for name in set(names).intersection(files):
            found[name].append(Path(parent) / name)
    return found


def category(row):
    group = row["group"]
    if group == "EN-noisy":
        require(row["condition"] in ("natural", "synthetic"), "Unexpected EN-noisy condition")
        return group + "-" + row["condition"]
    return group


def stable_rank(seed, *parts):
    return hashlib.sha256(":".join(map(str, (seed, *parts))).encode()).digest()


def speaker_key(row):
    return row.get("speaker_id") or row["source_id"]


def candidate_pools(train, policy):
    pools = {group: defaultdict(list) for group in policy["duration_shares"]}
    totals = Counter()
    count = 0
    with train.open("rb") as stream:
        while line := stream.readline():
            offset = stream.tell() - len(line)
            row = json.loads(line)
            require(row["split"] == "train", "Non-Train record in frozen fitting manifest")
            count += 1
            group = category(row)
            if group not in pools:
                continue
            n = row["num_samples"]
            require(n > 0 and row["sample_rate"] == SAMPLE_RATE and row["text_normalized"], "Invalid frozen Train record")
            identity = speaker_key(row)
            # Keep compact metadata in memory, and seek back to the exact frozen row only when selected.
            pools[group][identity].append((stable_rank(policy["seed"], row["id"]), offset, row["base_id"], row["waveform_sha256"], n))
            totals[group] += n
            if count % 100000 == 0:
                print(f"Scanned {count:,} frozen Train records", flush=True)
    require(count == 765933, "Frozen Train coverage differs from Notebook 41")
    return pools, totals


def balanced_candidates(pools, seed, group):
    """One recording per source/speaker per round, seeded ordering within each bucket."""
    keys = sorted(pools, key=lambda key: stable_rank(seed, group, key))
    queue = deque(deque(sorted(pools[key])) for key in keys)
    while queue:
        bucket = queue.popleft()
        yield bucket.popleft()
        if bucket:
            queue.append(bucket)


def verify_plan(folder, policy, args):
    path = folder / "stage1-plan.json"
    plan = read(path)
    require(canonical_hash({k: v for k, v in plan.items() if k != "plan_id"}) == plan["plan_id"], "Stage 1 plan ID differs")
    require(plan["policy_sha256"] == hash_file(args.source / "stage1.json")
            and plan["planner_sha256"] == hash_file(args.source / "stage1_data.py")
            and plan["train_manifest_sha256"] == policy["train_manifest_sha256"]
            and plan["stage_hours"] == args.stage_hours and plan["block_hours"] == args.block_hours,
            "Stage budget or code policy differs; align settings to the saved stage plan")
    for block in plan["blocks"]:
        require(hash_file(folder / block["file"]) == block["sha256"], "Saved Stage 1 block manifest differs")
    return plan


def build_plan(root, train, policy, args):
    require(0.01 <= args.block_hours <= args.stage_hours <= 500 and args.block_hours <= 10,
            "Choose a positive Stage 1 budget up to 500 hours and blocks up to 10 hours")
    require(abs(sum(policy["duration_shares"].values())-1) < 1e-8, "Invalid duration shares")
    temp = Path(tempfile.mkdtemp(prefix="plan-pending-", dir=root))
    (temp / "PRIVATE-blocks").mkdir()
    pools, available = candidate_pools(train, policy)
    generators = {group: balanced_candidates(pool, policy["seed"], group) for group, pool in pools.items()}
    total_samples = round(args.stage_hours * 3600 * SAMPLE_RATE)
    block_samples = round(args.block_hours * 3600 * SAMPLE_RATE)
    groups = list(policy["duration_shares"])
    targets = {group: round(total_samples * policy["duration_shares"][group]) for group in groups}
    require(all(available[g] >= targets[g] for g in groups), "Insufficient eligible data for the requested stage budget")
    seen_bases, seen_pcm, needed, noise_ids = set(), set(), set(), set()
    consumed, speakers, corpora = Counter(), defaultdict(Counter), Counter()
    blocks = []
    with train.open("rb") as stream:
        for number in range(1, math.ceil(total_samples / block_samples) + 1):
            rows, counts = [], Counter()
            boundary = min(total_samples, number*block_samples)
            for group in groups:
                target = round(boundary * policy["duration_shares"][group])
                while consumed[group] < target:
                    candidate = next(generators[group], None)
                    require(candidate is not None, f"Unique source pool exhausted in {group}; lower the stage budget")
                    _, offset, base_id, wave_sha, n = candidate
                    if base_id in seen_bases or wave_sha in seen_pcm:
                        continue
                    stream.seek(offset)
                    row = json.loads(stream.readline())
                    require(category(row) == group and row["base_id"] == base_id and row["waveform_sha256"] == wave_sha
                            and row["num_samples"] == n, "Selected frozen Train record changed")
                    seen_bases.add(base_id)
                    seen_pcm.add(wave_sha)
                    consumed[group] += n
                    counts[group] += n
                    speakers[group][speaker_key(row)] += n
                    corpora[row["corpus"]] += n
                    if row.get("storage") != "mounted_flac":
                        needed.add(row["shard_id"])
                    if row["condition"] == "synthetic":
                        noise_ids.add(row["noise_recipe"]["noise_id"])
                    rows.append(row)
            rows.sort(key=lambda row: stable_rank(policy["seed"], number, row["id"]))
            relative = f"PRIVATE-blocks/block-{number:04d}.jsonl"
            with (temp / relative).open("w", encoding="utf-8") as file:
                for row in rows:
                    file.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
            blocks.append({"number": number, "file": relative, "sha256": hash_file(temp / relative), "clips": len(rows),
                           "samples": sum(counts.values()), "samples_by_category": dict(counts)})
            print(f"Plan block {number}/{math.ceil(total_samples/block_samples)} | {len(rows):,} clips | {sum(consumed.values())/SAMPLE_RATE/3600:.2f} h", flush=True)
    numerator = sum(consumed.values())
    plan = {"stage": "S1", "policy_sha256": hash_file(args.source / "stage1.json"), "train_manifest_sha256": policy["train_manifest_sha256"],
            "planner_sha256": hash_file(args.source / "stage1_data.py"), "seed": policy["seed"], "stage_hours": args.stage_hours, "block_hours": args.block_hours, "sample_rate": SAMPLE_RATE,
            "duration_targets": targets, "samples_by_category": dict(consumed), "available_samples_by_category": dict(available),
            "actual_duration_shares": {group: n / numerator for group, n in consumed.items()}, "samples_by_corpus": dict(corpora),
            "speaker_or_source_stats": {g: {"distinct_keys": len(c), "max_share": max(c.values())/sum(c.values())} for g, c in speakers.items()},
            "unique_base_clips": len(seen_bases), "unique_base_waveform_hashes": len(seen_pcm), "repeat_presentations": 0,
            "total_samples": numerator, "blocks": blocks, "needed_speech_shards": sorted(needed), "noise_ids": sorted(noise_ids),
            "selection": "seeded per-source/speaker round robin; exact base and waveform dedup across all categories; cumulative audio-duration targets",
            "test_read": False}
    plan["plan_id"] = canonical_hash(plan)
    write(temp / "stage1-plan.json", plan)
    temp.rename(root / "plan")
    return plan


def copy_plan(prior, target, policy, args):
    plan = verify_plan(prior, policy, args)
    temp = Path(tempfile.mkdtemp(prefix="plan-restore-", dir=target.parent))
    (temp / "PRIVATE-blocks").mkdir()
    for block in plan["blocks"]:
        checked_copy(prior / block["file"], temp / block["file"], block["sha256"])
    checked_copy(prior / "stage1-plan.json", temp / "stage1-plan.json", hash_file(prior / "stage1-plan.json"))
    temp.rename(target)
    return plan


def select_resume(paths, policy, args):
    matches = []
    for path in paths:
        receipt = read(path)
        plan = read(path.parent / "plan/stage1-plan.json") if (path.parent / "plan/stage1-plan.json").is_file() else {}
        if (receipt.get("init_review_sha256") == policy["init_review_sha256"]
                and plan.get("policy_sha256") == hash_file(args.source / "stage1.json")
                and plan.get("stage_hours") == args.stage_hours and plan.get("block_hours") == args.block_hours):
            matches.append((receipt["completed_blocks"], path, receipt))
    require(matches, "Attach the private Stage 1 output containing stage1-progress.json and its plan/checkpoints")
    highest = max(item[0] for item in matches)
    choices = [(p, r) for n, p, r in matches if n == highest]
    require(len({hash_file(p) for p, _ in choices}) == 1, "Ambiguous latest Stage 1 predecessor; set RESUME_REPORT_OVERRIDE")
    return sorted(choices, key=lambda item: str(item[0]))[0]


def safe_relative(name):
    path = Path(name)
    require(not path.is_absolute() and ".." not in path.parts, "Unsafe checkpoint relative path")
    return path


def prepare(args, policy, base):
    root = args.root
    require((root / "inputs-review.json").is_file(), "Prepare the fixed Dev inputs first")
    names = discover_named(args.inputs, ("stage1-init-review.json", "stage1-progress.json", "PRIVATE-train.jsonl"))
    init_candidates = [Path(args.init_override)] if args.init_override else names["stage1-init-review.json"]
    matched = []
    for path in sorted(init_candidates):
        if path.is_file() and hash_file(path) == policy["init_review_sha256"]:
            for folder in (path.parent, path.parent / "parents"):
                if all((folder / policy[key]["file"]).is_file() for key in ("parent", "bridge")):
                    matched.append((path, folder))
    require(matched, "Attach the verified Notebook 43 initialization report and both parent checkpoint files")
    init_path, parent_folder = matched[0]
    init = read(init_path)
    require(init["stage1_parent"] == policy["parent"] and init["bridge_checkpoint"] == policy["bridge"]
            and init["training_updates"] == 0 and not init["test_scored"], "Wrong Stage 1 parent")
    checked_copy(init_path, root / "stage1-init-review.json", policy["init_review_sha256"])
    for key in ("parent", "bridge"):
        spec = policy[key]
        checked_copy(parent_folder / spec["file"], root / "parents" / spec["file"], spec["sha256"])
    resume_path = None
    if (root / "stage1-progress.json").is_file():
        plan = verify_plan(root / "plan", policy, args)
    elif args.resume or args.resume_override:
        resume_path, prior = select_resume([Path(args.resume_override)] if args.resume_override else names["stage1-progress.json"], policy, args)
        plan = verify_plan(root / "plan", policy, args) if (root / "plan/stage1-plan.json").is_file() else copy_plan(resume_path.parent / "plan", root / "plan", policy, args)
        require(prior["plan_id"] == plan["plan_id"], "Resume plan differs")
        for name in ("latest", "best"):
            entry = prior[name]
            relative = safe_relative(entry["file"])
            checked_copy(resume_path.parent / relative, root / relative, entry["sha256"])
        checked_copy(resume_path, root / "stage1-progress.json", hash_file(resume_path))
        print(f"Restored {prior['completed_blocks']} committed training blocks", flush=True)
    elif (root / "plan/stage1-plan.json").is_file():
        plan = verify_plan(root / "plan", policy, args)
    else:
        train = pinned_path([Path(args.train_override)] if args.train_override else names["PRIVATE-train.jsonl"],
                            policy["train_manifest_sha256"], "Notebook 41 frozen Train manifest")
        # Random reads of selected text rows are much faster on local storage than
        # through a mounted input. This is a bounded metadata copy, not speech.
        local_train = args.cache / "PRIVATE-train-scan.jsonl"
        if not local_train.is_file():
            require(shutil.disk_usage(args.cache).free >= 2*train.stat().st_size + policy["reserve_gib"]*GIB,
                    "Insufficient disk to stage frozen Train metadata and create the block plan")
            with tempfile.NamedTemporaryFile(dir=args.cache, delete=False) as stream:
                temporary = Path(stream.name)
                with train.open("rb") as source:
                    shutil.copyfileobj(source, stream, length=4*1024**2)
            require(hash_file(temporary) == policy["train_manifest_sha256"], "Local Train metadata copy differs")
            temporary.rename(local_train)
        require(hash_file(local_train) == policy["train_manifest_sha256"], "Preserved Train metadata differs")
        plan = build_plan(root, local_train, policy, args)
        local_train.unlink()
    found = discover(args.inputs)
    freeze = pinned_path(found["data-freeze.json"], base["data_freeze_report_sha256"], "Notebook 41 frozen split report")
    noise_candidates = [path.parent / "PRIVATE-noise.jsonl" for path in found["data-freeze.json"]]
    noise_path = pinned_path(noise_candidates, base["manifest_sha256"]["PRIVATE-noise.jsonl"], "frozen MUSAN manifest")
    noise = {row["id"]: row for row in read_rows(noise_path) if row["split"] == "train" and row["id"] in plan["noise_ids"]}
    require(set(noise) == set(plan["noise_ids"]), "Train noise bank assignments differ")
    needed = set(plan["needed_speech_shards"]) | {r["shard_id"] for r in noise.values() if r.get("storage") != "mounted_flac"}
    shards = locate_shards(found, base, needed)
    libri = locate_dataset(args.inputs, "victorling/librispeech-clean", args.libri_override)
    write(root / "PRIVATE-stage1-locations.json", {"plan_id": plan["plan_id"], "shards": {k: str(v) for k, v in shards.items()},
                                               "libri": str(libri), "noise_manifest": str(noise_path), "freeze_report": str(freeze)})
    write(root / "stage1-plan-review.json", {k: v for k, v in plan.items() if k not in ("needed_speech_shards", "noise_ids", "blocks")} | {"block_count": len(plan["blocks"])})
    print(f"Stage 1 plan {plan['plan_id'][:12]} | {plan['unique_base_clips']:,} clips | {plan['total_samples']/SAMPLE_RATE/3600:.2f} h", flush=True)


class StageAudioReader(AssemblyAudioReader):
    """Cache extracted shard member paths across blocks of the same Kaggle session."""
    def __init__(self, shards, mounts, index_root):
        super().__init__(shards, mounts)
        self.index_root = index_root
        self.index_root.mkdir(parents=True, exist_ok=True)

    def read(self, row):
        if row.get("storage") != "mounted_flac":
            folder = Path(self.shard_paths[row["shard_id"]])
            if not (folder / "audio.tar").is_file() and folder not in self.extracted:
                index = self.index_root / f"{digest(str(folder).encode())}.json"
                if index.is_file():
                    self.extracted[folder] = {k: folder / v for k, v in read(index).items()}
                else:
                    extension = ".mp3" if row.get("storage") == "cv27_mp3_tar" else ".flac"
                    files = {}
                    for path in folder.rglob(f"*{extension}"):
                        if path.is_file():
                            require(path.name not in files, "Ambiguous extracted shard member name")
                            files[path.name] = path
                    require(files, "Extracted shard is empty")
                    self.extracted[folder] = files
                    write(index, {key: str(path.relative_to(folder)) for key, path in files.items()})
        return super().read(row)


def render(args, policy, base):
    start = time.monotonic()
    plan = read(args.root / "plan/stage1-plan.json")
    block = plan["blocks"][args.block-1]
    require(block["number"] == args.block, "Unexpected block number")
    manifest = args.root / "plan" / block["file"]
    require(hash_file(manifest) == block["sha256"], "Stage block manifest changed")
    path = args.cache / f"block-{args.block:04d}"
    if (path / "cache.json").is_file():
        receipt = read(path / "cache.json")
        require(receipt["plan_id"] == plan["plan_id"] and receipt["block_sha256"] == block["sha256"]
                and hash_file(path / "pcm.bin") == receipt["pcm_sha256"], "Existing private PCM block differs")
        print(f"Reused verified PCM block {args.block}", flush=True)
        return
    require(shutil.disk_usage(args.cache).free >= policy["reserve_gib"]*GIB + block["samples"]*2, "Insufficient temporary disk for one PCM block")
    loc = read(args.root / "PRIVATE-stage1-locations.json")
    require(loc["plan_id"] == plan["plan_id"], "Stage source locator differs")
    noise_path = Path(loc["noise_manifest"])
    require(hash_file(noise_path) == base["manifest_sha256"]["PRIVATE-noise.jsonl"], "Noise manifest differs")
    noise = {row["id"]: row for row in read_rows(noise_path) if row["split"] == "train"}
    reader = StageAudioReader({k: Path(v) for k, v in loc["shards"].items()}, {"victorling/librispeech-clean": Path(loc["libri"])},
                              args.cache / "shard-indexes")
    rows = read_rows(manifest)
    require(len(rows) == block["clips"] and all(row["split"] == "train" for row in rows), "Incorrect training block")
    # Render in source order for locality; training reads the resulting PCM by manifest index.
    order = sorted(range(len(rows)), key=lambda i: (rows[i].get("shard_id", ""), rows[i].get("mounted_relative_path", ""), rows[i].get("audio_offset", 0)))
    temp = Path(tempfile.mkdtemp(prefix="pcm-pending-", dir=args.cache))
    index, samples, noise_cache, noise_bytes = [None]*len(rows), 0, OrderedDict(), 0
    with (temp / "pcm.bin").open("wb") as stream:
        for done, i in enumerate(order, 1):
            row = rows[i]
            pcm = reader.read(row)
            if row["condition"] == "synthetic":
                recipe = row["noise_recipe"]
                noise_id = recipe["noise_id"]
                nrow = noise[noise_id]
                require(nrow["waveform_sha256"] == recipe["noise_sha256"], "Frozen synthetic noise identity differs")
                if noise_id not in noise_cache:
                    waveform = reader.read(nrow)
                    while noise_cache and noise_bytes + waveform.nbytes > 128*1024**2:
                        _, dropped = noise_cache.popitem(last=False)
                        noise_bytes -= dropped.nbytes
                    noise_cache[noise_id] = waveform
                    noise_bytes += waveform.nbytes
                noise_cache.move_to_end(noise_id)
                pcm, evidence = render_noise(pcm, noise_cache[noise_id], recipe)
                require(abs(evidence["measured_snr_db"]-recipe["snr_db"]) < 1e-6, "Train synthetic SNR differs")
            else:
                require(digest(pcm.astype("<i2").tobytes()) == row["waveform_sha256"], "Train base waveform differs")
            require(pcm.ndim == 1 and len(pcm) == row["num_samples"] and pcm.dtype == np.dtype("<i2"), "Invalid rendered PCM")
            payload = pcm.tobytes()
            index[i] = {"id": row["id"], "offset": samples, "samples": len(pcm), "sha256": digest(payload)}
            stream.write(payload)
            samples += len(pcm)
            if done % 256 == 0 or done == len(rows):
                print(f"Render block {args.block}: {done:,}/{len(rows):,} | {time.monotonic()-start:.1f} s", flush=True)
    require(samples == block["samples"], "Rendered duration differs from plan")
    write(temp / "cache.json", {"plan_id": plan["plan_id"], "block_sha256": block["sha256"], "samples": samples,
                               "pcm_sha256": hash_file(temp / "pcm.bin"), "index": index, "seconds": time.monotonic()-start})
    require(not path.exists(), "Preserve the previous incomplete cache and retry with a fresh cache path")
    temp.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("prepare", "render"), required=True)
    for name in ("root", "inputs", "source", "cache"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stage-hours", type=float, default=500)
    parser.add_argument("--block-hours", type=float, default=10)
    parser.add_argument("--block", type=int, default=0)
    for name in ("init-override", "train-override", "resume-override", "libri-override"):
        parser.add_argument(f"--{name}", default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    policy, base = read(args.source / "stage1.json"), read(args.source / "baseline.json")
    require(hash_file(args.source / "baseline.json") == policy["baseline_config_sha256"], "Baseline config differs")
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        prepare(args, policy, base)
    else:
        require(args.block > 0, "Choose a valid block")
        render(args, policy, base)


if __name__ == "__main__":
    main()
