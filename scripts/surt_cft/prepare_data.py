"""Prepare private, resumable SURT CFT speech and noise shards on Kaggle."""

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
import uuid

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

# The notebook embeds the reusable module alongside this orchestration script.
try:
    from streaming_asr.datasets.cft_audio import (
        InvalidRecord, SAMPLE_RATE, decode_pcm, digest, flac_bytes,
        noise_recipe, normalize_reference, read_record, read_variant,
    )
except ModuleNotFoundError:
    from cft_audio import (
        InvalidRecord, SAMPLE_RATE, decode_pcm, digest, flac_bytes,
        noise_recipe, normalize_reference, read_record, read_variant,
    )

GIB = 1024 ** 3
SPLITS = ("test", "dev", "train")
SPLIT_KEYS = ("id", "source_id", "speaker_id", "original_sha256", "waveform_sha256")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(canonical(value) + b"\n")
    os.replace(temp, path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def records(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_row(stream, row):
    stream.write(canonical(row).decode() + "\n")


def ensure_space(path, required):
    free = shutil.disk_usage(path).free
    if free < required:
        raise RuntimeError(f"Insufficient disk space: {free / GIB:.2f} GiB free; "
                           f"need {required / GIB:.2f} GiB. Save completed shards and resume in a fresh session.")


def api_files(api, repo, revision, prefixes, split, kind, token):
    """Use repository file metadata at an immutable revision, with no audio download."""
    if isinstance(prefixes, str):
        prefixes = [prefixes]
    result = []
    for prefix in prefixes:
        parent = prefix.rstrip("/").rsplit("/", 1)[0] if not prefix.endswith("/") else prefix.rstrip("/")
        try:
            entries = list(api.list_repo_tree(repo, path_in_repo=parent, recursive=True,
                                             repo_type="dataset", revision=revision, token=token))
        except Exception as error:
            raise RuntimeError(f"Cannot list {repo} at {revision}: {type(error).__name__}. Check access and revision.") from None
        matched = []
        for entry in entries:
            path = getattr(entry, "path", "")
            if not path.startswith(prefix) or not path.endswith(".parquet"):
                continue
            size = getattr(entry, "size", None)
            lfs = getattr(entry, "lfs", None)
            sha = getattr(lfs, "sha256", None)
            if isinstance(lfs, dict):
                sha = lfs.get("sha256")
            if not size or not sha or len(sha) != 64:
                raise RuntimeError(f"Missing size or LFS SHA-256 for {repo}/{path}")
            identity = {"repo": repo, "revision": revision, "path": path, "size": size,
                        "sha256": sha, "split": split, "kind": kind}
            matched.append({**identity, "task_id": digest(canonical(identity))[:24]})
        if not matched:
            raise RuntimeError(f"No Parquet shards matched {repo}/{prefix} at the pinned revision")
        result.extend(sorted(matched, key=lambda x: x["path"]))
    return result


def make_plan(cfg, group, subset, source_budget_gib, token, code_hashes):
    spec = cfg["groups"][group]
    budget = int(source_budget_gib * GIB)
    api = HfApi()
    tasks = []
    if group == "neyshekar":
        noise = cfg["noise"]
        tasks.extend(api_files(api, noise["repo"], noise["revision"], noise["prefix"],
                               "bank", "noise", False))
    # Put fixed held-out panels first. Train-only tiers for GigaSpeech share the same dev/test paths.
    for split in ("dev", "test", "train"):
        prefixes = spec["paths"][split]
        if group == "gigaspeech":
            prefixes = prefixes.format(subset=subset)
        tasks.extend(api_files(api, spec["repo"], spec["revision"], prefixes, split,
                               "speech", token if group == "gigaspeech" else False))
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise RuntimeError("The source plan repeats a task")
    parts, part, total = [], [], 0
    for task in tasks:
        if part and total + task["size"] > budget:
            parts.append(part)
            part, total = [], 0
        part.append(task["task_id"])
        total += task["size"]
    if part:
        parts.append(part)
    plan = {"schema": cfg["schema"], "group": group, "subset": subset if group == "gigaspeech" else None,
            "config_sha256": digest(canonical(cfg)), "code_sha256": code_hashes,
            "source_budget_gib": source_budget_gib, "policy": cfg, "tasks": tasks, "parts": parts}
    plan["plan_id"] = digest(canonical(plan))[:24]
    return plan


def check_plan(plan):
    payload = {key: value for key, value in plan.items() if key != "plan_id"}
    if digest(canonical(payload))[:24] != plan["plan_id"]:
        raise ValueError("Preparation plan identity mismatch")


def plan_roots(root, inputs):
    paths = [root / "cft-plan.json"]
    if inputs.is_dir():
        paths.extend(sorted(inputs.rglob("cft-plan.json")))
    result = []
    for path in paths:
        if path.is_file():
            plan = load_json(path)
            check_plan(plan)
            result.append((path.parent, plan))
    return result


def print_plan(plan):
    sizes = {t["task_id"]: t["size"] for t in plan["tasks"]}
    print(f"Plan {plan['plan_id']} | {len(sizes)} source shards | {len(plan['parts'])} part(s)", flush=True)
    for number, part in enumerate(plan["parts"], 1):
        print(f"Part {number}: {len(part)} source shards, {sum(sizes[t] for t in part) / GIB:.2f} GiB input", flush=True)


def download(task, cache, token, reserve_bytes):
    """The Hub client resumes partial downloads; validate pinned bytes before use."""
    cache.mkdir(parents=True, exist_ok=True)
    existing = cache / task["path"]
    if existing.is_file() and existing.stat().st_size == task["size"] and file_hash(existing) == task["sha256"]:
        return existing
    # Keep the configured free-space margin even when the working and temporary
    # directories are on the same filesystem. Only this source shard is staged.
    ensure_space(cache, task["size"] + reserve_bytes)
    path = None
    for attempt in range(1, 4):
        try:
            path = Path(hf_hub_download(repo_id=task["repo"], repo_type="dataset",
                                        filename=task["path"], revision=task["revision"],
                                        token=token, local_dir=cache))
            break
        except Exception as error:
            print(f"Download attempt {attempt}/3: {type(error).__name__}", flush=True)
            if attempt == 3:
                raise RuntimeError("Source download failed. Check Hugging Face access, network and free disk, then retry.") from None
            time.sleep(10 * attempt)
    if path.stat().st_size != task["size"] or file_hash(path) != task["sha256"]:
        preserved = path.with_name(path.name + ".bad-" + uuid.uuid4().hex[:8])
        path.rename(preserved)
        raise RuntimeError("Downloaded source checksum mismatch; preserved the invalid file in temporary storage")
    return path


def required_columns(group, kind):
    if kind == "noise":
        return {"audio", "path"}
    if group == "neyshekar":
        return {"audio", "id", "text", "speaker_id", "duration"}
    if group == "librispeech":
        return {"audio", "id", "text", "speaker_id", "chapter_id"}
    return {"audio", "segment_id", "text", "speaker", "audio_id", "source", "begin_time", "end_time"}


def identity(row, task, group):
    repo = task["repo"]
    if task["kind"] == "noise":
        path = row["path"]
        if not isinstance(path, str) or not path.startswith("noise/") or not path.endswith(".wav"):
            raise InvalidRecord("unexpected_noise_source")
        return {"id": f"{repo}:{path}", "source_id": f"{repo}:{path}", "speaker_id": None,
                "source_path": path}
    if group == "gigaspeech":
        source = row["source"]
        if source not in (1, 2, "podcast", "youtube", "YouTube"):
            raise InvalidRecord("not_podcast_or_youtube")
        if not row["audio_id"] or not row["segment_id"]:
            raise InvalidRecord("missing_source_identity")
        speaker = str(row["speaker"] or "").strip()
        return {"id": f"{repo}:{row['segment_id']}", "source_id": f"{repo}:{row['audio_id']}",
                "speaker_id": f"{repo}:{speaker}" if speaker.lower() not in ("", "n/a", "none", "unknown") else None,
                "speaker_scope": "reported_unverified", "source_type": source,
                "begin_time": row["begin_time"], "end_time": row["end_time"]}
    if row["id"] is None or row["speaker_id"] is None or not str(row["speaker_id"]).strip():
        raise InvalidRecord("missing_speaker_or_recording_id")
    speaker = f"{repo}:{row['speaker_id']}"
    source = f"{speaker}:{row['chapter_id']}" if group == "librispeech" else f"{repo}:{row['id']}"
    return {"id": f"{repo}:{row['id']}", "source_id": source, "speaker_id": speaker,
            "speaker_scope": "official_release"}


def declared_duration(row, group):
    value = row.get("duration")
    if group == "gigaspeech" and row.get("begin_time") is not None and row.get("end_time") is not None:
        value = row["end_time"] - row["begin_time"]
    if isinstance(value, (float, int)) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


def prepare_record(raw, task, plan, index):
    cfg, group = plan["policy"], plan["group"]
    kind = task["kind"]
    row = {**identity(raw, task, group), "kind": kind, "split": task["split"],
           "repo": task["repo"], "revision": task["revision"], "source_shard": task["path"],
           "source_row": index, "shard_id": task["task_id"],
           "license": cfg["noise"]["license"] if kind == "noise" else cfg["groups"][group]["license"]}
    if kind == "speech":
        spec = cfg["groups"][group]
        row.update(language=spec["language"], group=spec["group"], text_original=raw["text"],
                   text_normalized=normalize_reference(raw["text"], spec["language"]),
                   declared_seconds=declared_duration(raw, group),
                   quality_state="natural_noise_and_single_speaker_review_required" if group == "gigaspeech"
                   else "official_single_speaker_candidate",
                   augmentation="required_musan" if group == "neyshekar" else
                   "optional_musan_replay" if group == "librispeech" else "none")
    audio = raw["audio"]
    if not isinstance(audio, dict) or not isinstance(audio.get("bytes"), bytes) or not audio["bytes"]:
        raise InvalidRecord("missing_embedded_audio_bytes")
    pcm, measured = decode_pcm(audio["bytes"], max_seconds=cfg["noise"]["maximum_seconds"] if kind == "noise"
                              else cfg["max_seconds"])
    row.update(measured)
    if kind == "noise":
        # All exact duplicate waveforms belong to one split, independently of filenames.
        bucket = int(row["waveform_sha256"][:8], 16) % 100
        train, dev, _ = cfg["noise"]["partition_percent"]
        row["split"] = "train" if bucket < train else "dev" if bucket < train + dev else "test"
    return row, pcm


def eligibility(row, cfg):
    if row["duration"] < cfg["min_seconds"]:
        return "too_short"
    if row["rms_dbfs"] < cfg["minimum_rms_dbfs"]:
        return "near_silence"
    if row["clipped_fraction"] > cfg["maximum_clipped_fraction"]:
        return "excessive_clipping"
    if row["kind"] == "speech" and row["declared_seconds"] is not None:
        if abs(row["duration"] - row["declared_seconds"]) > max(0.10, 0.02 * row["duration"]):
            return "duration_disagreement"
    return None


def add_audio(archive, row, pcm, max_tar_bytes):
    audio = flac_bytes(pcm)
    padded_audio_bytes = ((len(audio) + tarfile.BLOCKSIZE - 1) // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE
    projected_bytes = archive.offset + tarfile.BLOCKSIZE + padded_audio_bytes + tarfile.RECORDSIZE
    if projected_bytes > max_tar_bytes:
        raise RuntimeError("Local output budget reached. Save completed shards and resume this part in a fresh session.")
    member = tarfile.TarInfo(digest(row["id"].encode()) + ".flac")
    member.size = len(audio)
    member.mode = 0o600
    # USTAR short name/size gives exactly one 512-byte header; the offset is portable.
    row.update(audio_member=member.name, audio_offset=archive.offset + 512,
               audio_bytes=len(audio), flac_sha256=digest(audio))
    archive.addfile(member, io.BytesIO(audio))


def verify_receipt(folder, task, plan):
    receipt = load_json(folder / "receipt.json")
    if (receipt["task"] != task or receipt["policy_sha256"] != plan["config_sha256"]
            or receipt["code_sha256"] != plan["code_sha256"]):
        raise ValueError(f"Incompatible saved shard {folder.name}")
    for name in ("audio.tar", "manifest.jsonl", "exclusions.jsonl"):
        expected = receipt["files"][name]
        path = folder / name
        if path.stat().st_size != expected["bytes"] or file_hash(path) != expected["sha256"]:
            raise ValueError(f"Saved shard checksum mismatch: {folder.name}/{name}")
    return receipt


def prepare_task(task, plan, root, cache, token, limit_bytes, reserve_bytes):
    final = root / "shards" / task["task_id"]
    final.parent.mkdir(exist_ok=True)
    if final.exists():
        raise RuntimeError("Refusing to overwrite an existing shard")
    prior_bytes = sum(path.stat().st_size for path in (root / "shards").glob("*/audio.tar"))
    if prior_bytes + tarfile.RECORDSIZE >= limit_bytes:
        raise RuntimeError("Local output budget reached before download. Save completed shards and resume in a fresh session.")
    source_cache = cache / task["task_id"]
    path = download(task, source_cache, token if task["repo"] == "speechcolab/gigaspeech" else False,
                    reserve_bytes)
    reader = pq.ParquetFile(path)
    columns = required_columns(plan["group"], task["kind"])
    if not columns.issubset(reader.schema_arrow.names):
        raise RuntimeError(f"Unexpected source schema, missing {sorted(columns - set(reader.schema_arrow.names))}")
    temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=final.parent))
    start = time.monotonic()
    accepted, rejected, seconds = Counter(), Counter(), defaultdict(float)
    excluded_seconds = defaultdict(float)
    excluded_measured = Counter()
    excluded_declared_seconds = defaultdict(float)
    seen_ids = set()
    total = reader.metadata.num_rows
    index = 0
    try:
        with (tarfile.open(temporary / "audio.tar", "w", format=tarfile.USTAR_FORMAT) as archive,
              (temporary / "manifest.jsonl").open("w", encoding="utf-8") as manifest,
              (temporary / "exclusions.jsonl").open("w", encoding="utf-8") as exclusions):
            for batch in reader.iter_batches(batch_size=64, columns=sorted(columns)):
                ensure_space(root, reserve_bytes + 128 * 1024 ** 2)
                if prior_bytes + archive.offset >= limit_bytes:
                    raise RuntimeError("Local output budget reached. Save completed shards and resume this part in a fresh session.")
                for raw in batch.to_pylist():
                    row = None
                    try:
                        row, pcm = prepare_record(raw, task, plan, index)
                        reason = eligibility(row, plan["policy"])
                        if row["id"] in seen_ids:
                            reason = "repeated_id_in_shard"
                        if reason:
                            raise InvalidRecord(reason)
                        add_audio(archive, row, pcm, limit_bytes - prior_bytes)
                        write_row(manifest, row)
                        seen_ids.add(row["id"])
                        accepted[row["split"]] += 1
                        seconds[row["split"]] += row["duration"]
                    except InvalidRecord as error:
                        reason = str(error)
                        duration = row.get("duration") if row else None
                        if duration is not None:
                            excluded_seconds[reason] += duration
                            excluded_measured[reason] += 1
                        try:
                            keys = identity(raw, task, plan["group"])
                        except InvalidRecord:
                            keys = {}
                        declared = declared_duration(raw, plan["group"])
                        if declared is not None:
                            excluded_declared_seconds[reason] += declared
                        if row is not None:
                            keys.update({name: row[name] for name in ("original_sha256", "waveform_sha256")})
                        elif isinstance(raw.get("audio"), dict) and isinstance(raw["audio"].get("bytes"), bytes):
                            keys["original_sha256"] = digest(raw["audio"]["bytes"])
                        write_row(exclusions, {**keys, "source_row": index, "split": task["split"],
                                               "reason": reason, "decoded_seconds": duration,
                                               "declared_seconds": declared})
                        rejected[reason] += 1
                    index += 1
                if index % 512 == 0 or index == total:
                    print(f"  {index:,}/{total:,} rows | {sum(accepted.values()):,} retained | "
                          f"{sum(seconds.values()) / 3600:.2f} h | {time.monotonic() - start:.0f} s", flush=True)
        if index != total or index != sum(accepted.values()) + sum(rejected.values()):
            raise RuntimeError("Row accounting mismatch")
        if total and not accepted and (rejected["audio_decode_failure"] + rejected["missing_embedded_audio_bytes"] == total):
            raise RuntimeError("All rows failed audio decode or embedded-byte validation. Review this source shard before retrying.")
        files = {name: {"bytes": (temporary / name).stat().st_size, "sha256": file_hash(temporary / name)}
                 for name in ("audio.tar", "manifest.jsonl", "exclusions.jsonl")}
        if prior_bytes + files["audio.tar"]["bytes"] > limit_bytes:
            raise RuntimeError("Completed shard exceeds local output budget; resume in a fresh session")
        # Check random-access offset and stored hashes before publishing the receipt.
        first = next(records(temporary / "manifest.jsonl"), None)
        if first is not None:
            read_record(temporary, first)
        receipt = {"task": task, "policy_sha256": plan["config_sha256"], "code_sha256": plan["code_sha256"],
                   "files": files, "rows": index, "retained_by_split": dict(accepted),
                   "seconds_by_split": dict(seconds), "excluded_by_reason": dict(rejected),
                   "excluded_decoded_seconds": dict(excluded_seconds), "excluded_measured_rows": dict(excluded_measured),
                   "excluded_declared_seconds": dict(excluded_declared_seconds),
                   "elapsed_seconds": time.monotonic() - start,
                   "versions": {name: importlib.metadata.version(name) for name in
                                ("numpy", "scipy", "soundfile", "pyarrow", "huggingface_hub")}}
        write_json(temporary / "receipt.json", receipt)
        temporary.rename(final)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    # Only remove the disposable source copy after the prepared artifact is durable.
    shutil.rmtree(source_cache)
    print(f"  Saved verified shard {task['task_id']} | {sum(accepted.values()):,} rows", flush=True)
    return receipt


def available_shards(roots, plan, *, include_noise=False):
    tasks = {task["task_id"]: (task, plan) for task in plan["tasks"]}
    if include_noise:
        for _, other in roots:
            if (other["group"] == "neyshekar" and other["config_sha256"] == plan["config_sha256"]
                    and other["code_sha256"] == plan["code_sha256"]):
                tasks.update({task["task_id"]: (task, other) for task in other["tasks"] if task["kind"] == "noise"})
    found = {}
    for root, other in roots:
        if (other["config_sha256"] != plan["config_sha256"] or other["code_sha256"] != plan["code_sha256"]
                or (other["group"] != plan["group"] and not (include_noise and other["group"] == "neyshekar"))):
            continue
        for folder in sorted((root / "shards").glob("*")):
            if folder.name not in tasks or not (folder / "receipt.json").is_file():
                continue
            task, owner = tasks[folder.name]
            print(f"Verifying saved shard {folder.name}", flush=True)
            receipt = verify_receipt(folder, task, owner)
            if folder.name in found:
                if receipt["files"] != found[folder.name][1]["files"]:
                    raise ValueError("Two mounted copies disagree for the same shard identity")
                continue
            found[folder.name] = (folder, receipt)
    return found


def deduplicate(rows, protected):
    """Prefer official held-out splits and keep all known source/speaker keys disjoint."""
    selected, conflicts = [], Counter()
    conflict_seconds = Counter()
    seen_ids, seen_waves, seen_originals = set(), set(), set()
    for split in SPLITS:
        split_rows = sorted((r for r in rows if r["split"] == split), key=lambda r: r["id"])
        higher = [s for s in SPLITS if SPLITS.index(s) < SPLITS.index(split)]
        forbidden = set().union(*(protected[s] for s in higher))
        for row in split_rows:
            keys = {(name, row[name]) for name in SPLIT_KEYS if row.get(name)}
            if keys & forbidden:
                reason = f"{split}:higher_priority_identity_or_audio"
                conflicts[reason] += 1
                conflict_seconds[reason] += row["duration"]
            elif (row["id"] in seen_ids or row["waveform_sha256"] in seen_waves
                  or row["original_sha256"] in seen_originals):
                reason = f"{split}:duplicate_recording"
                conflicts[reason] += 1
                conflict_seconds[reason] += row["duration"]
            else:
                selected.append(row)
                seen_ids.add(row["id"])
                seen_waves.add(row["waveform_sha256"])
                seen_originals.add(row["original_sha256"])
    return selected, conflicts, conflict_seconds


def catalogue(root, inputs, plan):
    found = available_shards(plan_roots(root, inputs), plan, include_noise=True)
    speech, noise = [], []
    protected = {split: set() for split in SPLITS}
    excluded, raw_rows, noise_raw_rows = Counter(), 0, 0
    raw_by_split = Counter()
    excluded_decoded, excluded_declared, excluded_measured = Counter(), Counter(), Counter()
    task_ids = {t["task_id"] for t in plan["tasks"]}
    for folder, receipt in found.values():
        task = receipt["task"]
        if task["task_id"] in task_ids and task["kind"] == "speech":
            raw_rows += receipt["rows"]
            raw_by_split[task["split"]] += receipt["rows"]
            excluded.update(receipt["excluded_by_reason"])
            excluded_decoded.update(receipt["excluded_decoded_seconds"])
            excluded_declared.update(receipt["excluded_declared_seconds"])
            excluded_measured.update(receipt["excluded_measured_rows"])
        if task["kind"] == "noise":
            noise_raw_rows += receipt["rows"]
            noise.extend(records(folder / "manifest.jsonl"))
            continue
        for row in records(folder / "manifest.jsonl"):
            speech.append(row)
            protected[row["split"]].update((name, row[name]) for name in SPLIT_KEYS if row.get(name))
        for row in records(folder / "exclusions.jsonl"):
            protected[row["split"]].update((name, row[name]) for name in SPLIT_KEYS if row.get(name))
    selected, conflicts, conflict_seconds = deduplicate(speech, protected)
    unique_noise, _, _ = deduplicate(noise, {split: set() for split in SPLITS})
    noise_by_split = {split: sorted((r for r in unique_noise if r["split"] == split), key=lambda r: r["id"])
                      for split in SPLITS}
    # Require the entire frozen two-shard noise bank before assigning deterministic recipes.
    expected_noise = {t["task_id"] for _, p in plan_roots(root, inputs) if p["group"] == "neyshekar"
                      and p["config_sha256"] == plan["config_sha256"] and p["code_sha256"] == plan["code_sha256"]
                      for t in p["tasks"] if t["kind"] == "noise"}
    noise_ready = bool(expected_noise) and expected_noise.issubset(found) and all(noise_by_split.values())
    stamp = uuid.uuid4().hex[:12]
    out = root / f"catalog-{stamp}"
    out.mkdir()
    with (out / "PRIVATE-noise.jsonl").open("w", encoding="utf-8") as stream:
        for row in unique_noise:
            write_row(stream, row)
    totals, speakers, sources = defaultdict(Counter), defaultdict(set), defaultdict(set)
    for row in selected:
        split = row["split"]
        totals[split]["rows"] += 1
        totals[split]["samples"] += row["num_samples"]
        if row.get("speaker_id"):
            speakers[split].add(row["speaker_id"])
        else:
            totals[split]["unknown_speaker_rows"] += 1
        sources[split].add(row["source_id"])
        if noise_ready and row["augmentation"] != "none":
            row["noise_recipe"] = noise_recipe(row, noise_by_split[split], plan["policy"]["seed"], plan["policy"]["snr_db"])
        else:
            row["noise_recipe"] = None
    with (out / "PRIVATE-candidates.jsonl").open("w", encoding="utf-8") as stream:
        for row in selected:
            write_row(stream, row)
    missing = sorted(task_ids - found.keys())
    part_status = []
    for number, tasks in enumerate(plan["parts"], 1):
        completed = sum(task in found for task in tasks)
        part_status.append({"part_index": number, "source_shards": len(tasks),
                            "completed_shards": completed, "complete": completed == len(tasks)})
    next_part = next((part["part_index"] for part in part_status if not part["complete"]), None)
    previews = []
    if noise_ready:
        shard_paths = {task: folder for task, (folder, _) in found.items()}
        noise_by_id = {row["id"]: row for row in unique_noise}
        for split in SPLITS:
            row = next((r for r in selected if r["split"] == split and r["noise_recipe"] is not None), None)
            if row is not None:
                pcm, evidence = read_variant(shard_paths, row, noise_by_id, noisy=True)
                preview = out / f"PRIVATE-{split}-noisy-preview.flac"
                preview.write_bytes(flac_bytes(pcm))
                previews.append({"split": split, "duration": len(pcm) / SAMPLE_RATE,
                                 "target_snr_db": row["noise_recipe"]["snr_db"], **evidence})
    spec = plan["policy"]["groups"][plan["group"]]
    expected_rows = (spec["expected_raw_rows_by_subset"][plan["subset"]] if plan["group"] == "gigaspeech"
                     else spec["expected_raw_rows"])
    observed_rows = {split: raw_by_split[split] for split in SPLITS}
    report = {"plan_id": plan["plan_id"], "group": plan["group"], "source_complete": not missing,
              "all_speech_splits_nonempty": all(totals[s]["rows"] > 0 for s in SPLITS),
              "expected_raw_speech_rows": expected_rows, "observed_raw_speech_rows": observed_rows,
              "raw_speech_counts_match_card": observed_rows == expected_rows if not missing else None,
              "completed_tasks": sorted(task_ids & found.keys()), "missing_tasks": missing,
              "parts": part_status, "next_part_index": next_part,
              "raw_speech_rows_in_completed_tasks": raw_rows, "raw_noise_rows": noise_raw_rows, "excluded_by_reason": dict(excluded),
              "excluded_decoded_seconds": dict(excluded_decoded),
              "excluded_declared_seconds": dict(excluded_declared),
              "excluded_measured_rows": dict(excluded_measured),
              "within_corpus_conflicts": dict(conflicts), "conflict_seconds": dict(conflict_seconds),
              "noise_bank_complete": noise_ready,
              "noise_by_split": {split: len(rows) for split, rows in noise_by_split.items()},
              "rendered_noise_previews": previews,
              "global_split_frozen": False, "natural_noise_review_required": plan["group"] == "gigaspeech",
              "split_candidates": {split: {**dict(totals[split]),
                                            "hours": totals[split]["samples"] / SAMPLE_RATE / 3600,
                                            "known_speakers": len(speakers[split]), "sources": len(sources[split])}
                                   for split in SPLITS},
              "manifests": {name: file_hash(out / name) for name in ("PRIVATE-candidates.jsonl", "PRIVATE-noise.jsonl")}}
    write_json(out / "dataset-review.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if next_part is None:
        print("All planned parts are complete.", flush=True)
    else:
        print(f"Next PART_INDEX = {next_part}. Save completed outputs and mount them before continuing.", flush=True)
    print(f"Share only aggregate report: {out / 'dataset-review.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=("plan", "prepare", "catalog"), required=True)
    parser.add_argument("--group", choices=("neyshekar", "librispeech", "gigaspeech"), required=True)
    parser.add_argument("--subset", choices=("xs", "s", "m"), default="s")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--part", type=int, default=1)
    parser.add_argument("--source-budget-gib", type=float, required=True)
    parser.add_argument("--output-limit-gib", type=float, default=9)
    parser.add_argument("--reserve-gib", type=float, default=2)
    args = parser.parse_args()
    if min(args.source_budget_gib, args.output_limit_gib, args.reserve_gib) <= 0:
        parser.error("Disk budgets must be positive")
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    cfg = load_json(args.config)
    if cfg["sample_rate"] != SAMPLE_RATE:
        raise ValueError("Sample-rate contract mismatch")
    code_hashes = {"prepare_data.py": file_hash(Path(__file__)),
                   "cft_audio.py": file_hash(sys.modules[decode_pcm.__module__].__file__)}
    # Public datasets use anonymous access. Never put a secret in a CLI option, log or receipt.
    token = os.environ.get("HF_TOKEN") if args.group == "gigaspeech" else False
    if args.group == "gigaspeech" and args.action in ("plan", "prepare") and not token:
        raise RuntimeError("Add the authorized Hugging Face read token as Kaggle Secret HF_TOKEN")
    matching = [p for _, p in plan_roots(root, args.inputs) if p["group"] == args.group
                and p["subset"] == (args.subset if args.group == "gigaspeech" else None)
                and p["config_sha256"] == digest(canonical(cfg)) and p["code_sha256"] == code_hashes
                and p["source_budget_gib"] == args.source_budget_gib]
    if len({p["plan_id"] for p in matching}) > 1:
        raise RuntimeError("Multiple different plans match. Mount only the intended plan's outputs.")
    plan_path = root / "cft-plan.json"
    if matching:
        plan = matching[0]
    elif args.action == "plan":
        plan = make_plan(cfg, args.group, args.subset, args.source_budget_gib, token, code_hashes)
    else:
        raise RuntimeError("Run the plan cell first")
    if plan_path.exists() and load_json(plan_path) != plan:
        raise RuntimeError("Existing output belongs to another plan. Use a fresh output directory.")
    if not plan_path.exists():
        write_json(plan_path, plan)
    if args.action == "plan":
        print_plan(plan)
        return
    if args.action == "catalog":
        catalogue(root, args.inputs, plan)
        return
    if not 1 <= args.part <= len(plan["parts"]):
        raise ValueError("PART_INDEX is outside the saved plan")
    done = available_shards(plan_roots(root, args.inputs), plan)
    tasks = {t["task_id"]: t for t in plan["tasks"]}
    part = plan["parts"][args.part - 1]
    print(f"Preparing part {args.part}/{len(plan['parts'])}, plan {plan['plan_id']}", flush=True)
    for number, task_id in enumerate(part, 1):
        task = tasks[task_id]
        if task_id in done:
            print(f"[{number}/{len(part)}] Reused verified shard {task_id}", flush=True)
            continue
        print(f"[{number}/{len(part)}] {task['repo']}/{task['path']} ({task['size'] / GIB:.2f} GiB)", flush=True)
        ensure_space(root, int(args.reserve_gib * GIB) + 128 * 1024 ** 2)
        prepare_task(task, plan, root, args.cache, token, int(args.output_limit_gib * GIB), int(args.reserve_gib * GIB))
    print("Selected part complete. Run the catalogue cell and Save Version with Files privately.", flush=True)


if __name__ == "__main__":
    main()
