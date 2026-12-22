"""Prepare CFT data from audited Kaggle mounts and the required GigaSpeech HF splits.

The legacy preparation source remains unchanged so Notebook 37 receipts stay usable.
LibriSpeech stores manifests pointing to native FLAC files. Mounted GigaSpeech Test
is verified and prepared into the existing shard format; only Dev/Train use the Hub.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile
import time
import uuid

import pyarrow as pa
import pyarrow.compute as pc
from huggingface_hub import HfApi

import prepare_data as base
try:
    from streaming_asr.datasets.cft_mounted_audio import MountedAudioReader, locate_dataset, relative_file, verify_virtual_tar
except ModuleNotFoundError:
    from cft_mounted_audio import MountedAudioReader, locate_dataset, relative_file, verify_virtual_tar

LIBRI_SPLITS = {"dev-clean": "dev", "test-clean": "test", "train-clean-100": "train", "train-clean-360": "train"}
SPLITS = base.SPLITS
GIB = base.GIB


def hash_sources(mounted_path):
    legacy = {"prepare_data.py": base.file_hash(Path(base.__file__)),
              "cft_audio.py": base.file_hash(Path(sys.modules[base.decode_pcm.__module__].__file__))}
    current = {**legacy, "prepare_mounted.py": base.file_hash(Path(__file__)),
               "cft_mounted_audio.py": base.file_hash(Path(sys.modules[MountedAudioReader.__module__].__file__)),
               "mounted_inputs.json": base.file_hash(mounted_path)}
    return legacy, current


def put_index(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing mounted index differs: {path.name}")
        return
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def make_libri_tasks(mount, output, cfg, mounted):
    spec = cfg["groups"]["librispeech"]
    root = mount / mounted["data_directory"]
    if not root.is_dir():
        raise FileNotFoundError(f"LibriSpeech directory missing: {root}")
    tasks = []
    speaker_sets = defaultdict(set)
    seen_ids = set()
    for official, split in LIBRI_SPLITS.items():
        directory = root / official
        if not directory.is_dir():
            raise FileNotFoundError(f"Required official split missing: {directory}")
        by_id = {}
        references = {}
        chapters = []
        for parent, _, names in os.walk(directory):
            for name in names:
                path = Path(parent) / name
                if name.endswith(".trans.txt"):
                    chapters.append(path)
                if not name.endswith(".flac"):
                    continue
                parts = path.relative_to(directory).parts
                identifier = path.stem
                if (len(parts) != 3 or not re.fullmatch(r"\d+-\d+-\d+", identifier)
                        or identifier.split("-")[:2] != list(parts[:2]) or identifier in by_id):
                    raise ValueError(f"Unexpected or duplicate official LibriSpeech recording ID in {official}")
                by_id[identifier] = path.relative_to(mount).as_posix()
        for path in sorted(chapters):
            for line in path.read_text(encoding="utf-8").splitlines():
                fields = line.strip().split(maxsplit=1)
                if len(fields) != 2 or not fields[1] or fields[0] in references:
                    raise ValueError(f"Invalid or duplicate chapter reference in {official}")
                identifier, text = fields
                expected_name = f"{identifier.rsplit('-', 1)[0]}.trans.txt"
                if path.name != expected_name or by_id.get(identifier) != path.with_name(identifier + ".flac").relative_to(mount).as_posix():
                    raise ValueError(f"Chapter reference does not match mounted audio in {official}")
                references[identifier] = text
        expected = mounted["expected_raw_rows"][official]
        if len(by_id) != expected or set(by_id) != references.keys() or seen_ids.intersection(by_id):
            raise ValueError(f"Mounted {official} is incomplete or contains duplicate/missing IDs: "
                             f"audio={len(by_id)}, references={len(references)}, expected={expected}")
        seen_ids.update(by_id)
        rows = []
        for identifier in sorted(by_id):
            speaker, chapter, _ = identifier.split("-")
            speaker_sets[split].add(speaker)
            rows.append({"id": identifier, "speaker_id": int(speaker), "chapter_id": int(chapter),
                         "text": references[identifier], "mounted_relative_path": by_id[identifier]})
        print(f"Mounted {official}: {len(rows):,} matched audio/reference IDs", flush=True)
        for start in range(0, len(rows), mounted["chunk_rows"]):
            chunk = rows[start:start + mounted["chunk_rows"]]
            payload = b"".join(base.canonical(row) + b"\n" for row in chunk)
            sha = base.digest(payload)
            identity = {"repo": spec["repo"], "revision": f"kaggle-index-sha256:{sha}", "sha256": sha,
                        "size": 0, "raw_rows": len(chunk), "split": split, "official_split": official,
                        "kind": "speech", "input_kind": "mounted_flac", "kaggle_ref": mounted["kaggle_ref"]}
            task_id = base.digest(base.canonical(identity))[:24]
            relative = f"indexes/{task_id}.jsonl"
            put_index(output / relative, payload)
            tasks.append({**identity, "task_id": task_id, "path": relative})
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            if speaker_sets[a] & speaker_sets[b]:
                raise ValueError(f"Mounted LibriSpeech speaker overlap between {a} and {b}")
    return tasks


@contextmanager
def arrow_reader(path):
    """Hugging Face save_to_disk uses Arrow IPC streams; also accept IPC files."""
    with pa.memory_map(str(path), "r") as stream:
        try:
            reader = pa.ipc.open_stream(stream)
        except pa.ArrowInvalid:
            stream.seek(0)
            reader = pa.ipc.open_file(stream)
            yield reader.schema, (reader.get_batch(i) for i in range(reader.num_record_batches))
        else:
            yield reader.schema, iter(reader)


def make_giga_test_tasks(mount, cfg, mounted):
    root = mount / mounted["data_directory"]
    splits = base.load_json(root / "dataset_dict.json").get("splits")
    if splits != ["test"]:
        raise ValueError(f"Expected a saved Test-only Arrow dataset, found {splits}")
    directory = root / "test"
    state = base.load_json(directory / "state.json")
    paths = sorted(entry["filename"] for entry in state["_data_files"])
    if (len(paths) != mounted["expected_test_shards"] or len(set(paths)) != len(paths)
            or set(paths) != {p.name for p in directory.glob("*.arrow")}):
        raise ValueError("The mounted GigaSpeech Test Arrow shard inventory is incomplete")
    required = base.required_columns("gigaspeech", "speech")
    seen = set()
    tasks = []
    for name in paths:
        path = relative_file(directory, name)
        rows = 0
        with arrow_reader(path) as (schema, batches):
            if not required.issubset(schema.names):
                raise ValueError(f"Unexpected mounted Arrow schema, missing {sorted(required - set(schema.names))}")
            audio_type = schema.field("audio").type
            if not pa.types.is_struct(audio_type) or audio_type.get_field_index("bytes") < 0:
                raise ValueError("Mounted Test must contain embedded audio bytes")
            for batch in batches:
                audio_column = batch.column(schema.get_field_index("audio"))
                audio_bytes = audio_column.field("bytes")
                if (audio_column.null_count or audio_bytes.null_count
                        or (batch.num_rows and pc.min(pc.binary_length(audio_bytes)).as_py() <= 0)):
                    raise ValueError(f"Mounted Test contains missing embedded audio in {name}")
                for identifier in batch.column(schema.get_field_index("segment_id")).to_pylist():
                    if not identifier or identifier in seen:
                        raise ValueError("Missing or duplicate mounted Test segment ID")
                    seen.add(identifier)
                rows += batch.num_rows
        sha = base.file_hash(path)
        identity = {"repo": cfg["groups"]["gigaspeech"]["repo"], "revision": f"kaggle-arrow-sha256:{sha}",
                    "path": path.relative_to(mount).as_posix(), "sha256": sha, "size": path.stat().st_size,
                    "raw_rows": rows, "split": "test", "kind": "speech", "input_kind": "mounted_arrow",
                    "kaggle_ref": mounted["kaggle_ref"]}
        tasks.append({**identity, "task_id": base.digest(base.canonical(identity))[:24]})
        print(f"Verified mounted GigaSpeech Test shard {name}: {rows:,} IDs and source SHA-256", flush=True)
    if len(seen) != mounted["expected_test_rows"]:
        raise ValueError(f"Mounted Test count {len(seen)} differs from expected {mounted['expected_test_rows']}; check the input before continuing")
    return tasks


def remote_tasks(cfg, subset, mounted, token):
    if mounted["download_splits"] != ["dev", "train"]:
        raise ValueError("The hybrid plan must only download Dev and Train")
    spec = cfg["groups"]["gigaspeech"]
    api = HfApi()
    tasks = []
    for split in mounted["download_splits"]:
        tasks.extend(base.api_files(api, spec["repo"], spec["revision"], spec["paths"][split].format(subset=subset),
                                    split, "speech", token))
    return tasks


def group_parts(local, remote, budget):
    # Separate local Test verification/preparation from the remote Train/Dev parts.
    parts = [[task["task_id"] for task in local]]
    part, total = [], 0
    for task in remote:
        if part and total + task["size"] > budget:
            parts.append(part)
            part, total = [], 0
        part.append(task["task_id"])
        total += task["size"]
    if part:
        parts.append(part)
    return parts


def make_plan(cfg, mounted, group, subset, budget, token, hashes, local):
    remote = remote_tasks(cfg, subset, mounted, token) if group == "gigaspeech" else []
    tasks = local + remote
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate preparation task ID")
    plan = {"schema": cfg["schema"], "group": group, "subset": subset if group == "gigaspeech" else None,
            "config_sha256": base.digest(base.canonical(cfg)), "code_sha256": hashes,
            "source_budget_gib": budget, "policy": cfg, "mounted_input": mounted,
            "tasks": tasks, "parts": group_parts(local, remote, int(budget * GIB))}
    plan["plan_id"] = base.digest(base.canonical(plan))[:24]
    return plan


def print_plan(plan):
    tasks = {task["task_id"]: task for task in plan["tasks"]}
    print(f"Plan {plan['plan_id']} | {len(tasks)} tasks | {len(plan['parts'])} parts", flush=True)
    for number, ids in enumerate(plan["parts"], 1):
        local = sum("input_kind" in tasks[task] for task in ids)
        download = sum(tasks[task]["size"] for task in ids if "input_kind" not in tasks[task])
        print(f"Part {number}: {local} mounted tasks, {len(ids)-local} remote shards, {download / GIB:.2f} GiB download", flush=True)


def plan_roots(root, inputs, mount):
    # Avoid walking the large original corpus or extracted shard members every
    # time a cell needs the small saved plan files.
    paths = [root / "cft-plan.json"]
    for parent, directories, names in os.walk(inputs):
        folder = Path(parent)
        if folder == mount:
            directories.clear()
            continue
        if "cft-plan.json" in names:
            paths.append(folder / "cft-plan.json")
            directories.clear()
    result = []
    for path in paths:
        if path.is_file():
            plan = base.load_json(path)
            base.check_plan(plan)
            result.append((path.parent, plan))
    return result


def read_local_index(root, task):
    path = root / task["path"]
    if not path.is_file() or base.file_hash(path) != task["sha256"]:
        raise ValueError(f"Missing or altered local index {task['path']}. Rerun section 3.")
    rows = list(base.records(path))
    if len(rows) != task["raw_rows"]:
        raise ValueError("Mounted index row count mismatch")
    return rows


def evaluate_row(index, raw, task, plan, mount):
    row = None
    direct = task["input_kind"] == "mounted_flac"
    if direct:
        path = relative_file(mount, raw["mounted_relative_path"])
        raw = {**raw, "audio": {"bytes": path.read_bytes()}}
    try:
        row, pcm = base.prepare_record(raw, task, plan, index)
        reason = base.eligibility(row, plan["policy"])
        if reason:
            raise base.InvalidRecord(reason)
        row["source_provider"] = "kaggle"
        row["mounted_dataset_ref"] = task["kaggle_ref"]
        if direct:
            row.update(storage="mounted_flac", official_split=task["official_split"],
                       mounted_relative_path=raw["mounted_relative_path"],
                       original_bytes=len(raw["audio"]["bytes"]), max_seconds=plan["policy"]["max_seconds"])
            pcm = None  # The source stays mounted; never write a duplicate of the waveform.
        else:
            row.update(storage="prepared_tar", mounted_source_sha256=task["sha256"])
        return row, pcm, None
    except base.InvalidRecord as error:
        try:
            keys = base.identity(raw, task, plan["group"])
        except base.InvalidRecord:
            keys = {}
        if row is not None:
            keys.update({name: row[name] for name in ("original_sha256", "waveform_sha256")})
        elif isinstance(raw.get("audio"), dict) and isinstance(raw["audio"].get("bytes"), bytes):
            keys["original_sha256"] = base.digest(raw["audio"]["bytes"])
        return None, None, {**keys, "source_row": index, "split": task["split"], "reason": str(error),
                           "decoded_seconds": row.get("duration") if row else None,
                           "declared_seconds": base.declared_duration(raw, plan["group"])}


def local_results(task, plan, root, mount, workers):
    if task["input_kind"] == "mounted_flac":
        rows = read_local_index(root, task)
        # Bounded concurrent reads avoid the per-file latency of the earlier serial inventory.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(rows), 64):
                jobs = [pool.submit(evaluate_row, i, rows[i], task, plan, mount)
                        for i in range(start, min(start + 64, len(rows)))]
                for job in jobs:
                    yield job.result()
    else:
        path = relative_file(mount, task["path"])
        if path.stat().st_size != task["size"] or base.file_hash(path) != task["sha256"]:
            raise ValueError("Mounted GigaSpeech Test Arrow file differs from its verified plan")
        columns = sorted(base.required_columns("gigaspeech", "speech"))
        index = 0
        with arrow_reader(path) as (schema, batches):
            if not set(columns).issubset(schema.names):
                raise ValueError("Mounted Test schema changed")
            for batch in batches:
                selected = batch.select([schema.get_field_index(name) for name in columns])
                for start in range(0, selected.num_rows, 32):
                    for raw in selected.slice(start, 32).to_pylist():
                        yield evaluate_row(index, raw, task, plan, mount)
                        index += 1


def prepare_local_task(task, plan, root, mount, workers, limit_bytes, reserve_bytes):
    directory = root / "shards"
    directory.mkdir(exist_ok=True)
    final = directory / task["task_id"]
    if final.exists():
        raise ValueError("Refusing to overwrite an existing shard")
    direct = task["input_kind"] == "mounted_flac"
    prior_bytes = sum(path.stat().st_size for path in directory.glob("*/audio.tar"))
    if not direct and prior_bytes + tarfile.RECORDSIZE >= limit_bytes:
        raise RuntimeError("Local audio output budget reached; save previous shards and resume the same part")
    temp = Path(tempfile.mkdtemp(prefix=".pending-", dir=directory))
    start = time.monotonic()
    retained, seconds, excluded = Counter(), Counter(), Counter()
    excluded_decoded, excluded_declared, excluded_measured = Counter(), Counter(), Counter()
    names = ["manifest.jsonl", "exclusions.jsonl"]
    seen = set()
    count = 0
    try:
        with ExitStack() as stack:
            manifest = stack.enter_context((temp / names[0]).open("w", encoding="utf-8"))
            exclusions = stack.enter_context((temp / names[1]).open("w", encoding="utf-8"))
            archive = None
            if not direct:
                names.append("audio.tar")
                archive = stack.enter_context(tarfile.open(temp / "audio.tar", "w", format=tarfile.USTAR_FORMAT))
            for row, pcm, rejection in local_results(task, plan, root, mount, workers):
                if count % 64 == 0:
                    base.ensure_space(root, reserve_bytes + 128 * 1024**2)
                if rejection is not None:
                    reason = rejection["reason"]
                    excluded[reason] += 1
                    if rejection["decoded_seconds"] is not None:
                        excluded_decoded[reason] += rejection["decoded_seconds"]
                        excluded_measured[reason] += 1
                    if rejection["declared_seconds"] is not None:
                        excluded_declared[reason] += rejection["declared_seconds"]
                    base.write_row(exclusions, rejection)
                else:
                    if row["id"] in seen:
                        raise ValueError("Duplicate mounted recording ID inside one task")
                    seen.add(row["id"])
                    if archive is not None:
                        base.add_audio(archive, row, pcm, limit_bytes - prior_bytes)
                    base.write_row(manifest, row)
                    retained[row["split"]] += 1
                    seconds[row["split"]] += row["duration"]
                count += 1
                if count % 256 == 0 or count == task["raw_rows"]:
                    elapsed = time.monotonic() - start
                    print(f"  {count:,}/{task['raw_rows']:,} | {sum(retained.values()):,} retained | "
                          f"{sum(seconds.values()) / 3600:.2f} h | {elapsed:.0f} s", flush=True)
        if count != task["raw_rows"] or count != sum(retained.values()) + sum(excluded.values()):
            raise ValueError("Mounted task row accounting mismatch")
        if count and not retained and excluded["audio_decode_failure"] + excluded["missing_embedded_audio_bytes"] == count:
            raise ValueError("All mounted task audio failed decoding or embedded-byte validation")
        files = {name: {"bytes": (temp / name).stat().st_size, "sha256": base.file_hash(temp / name)} for name in names}
        if not direct and prior_bytes + files["audio.tar"]["bytes"] > limit_bytes:
            raise RuntimeError("Local audio output budget exceeded; save completed shards and resume")
        first = next(base.records(temp / "manifest.jsonl"), None)
        if first is not None:
            if direct:
                MountedAudioReader({}, {task["kaggle_ref"]: mount}).read(first)
            else:
                base.read_record(temp, first)
        receipt = {"task": task, "policy_sha256": plan["config_sha256"], "code_sha256": plan["code_sha256"],
                   "files": files, "rows": count, "retained_by_split": dict(retained), "seconds_by_split": dict(seconds),
                   "excluded_by_reason": dict(excluded), "excluded_decoded_seconds": dict(excluded_decoded),
                   "excluded_measured_rows": dict(excluded_measured), "excluded_declared_seconds": dict(excluded_declared),
                   "elapsed_seconds": time.monotonic() - start,
                   "versions": {name: importlib.metadata.version(name) for name in
                                ("numpy", "scipy", "soundfile", "pyarrow", "huggingface_hub")}}
        base.write_json(temp / "receipt.json", receipt)
        temp.rename(final)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(f"  Saved verified task {task['task_id']} | {sum(retained.values()):,} rows", flush=True)


def verify_receipt(folder, task, owner):
    receipt = base.load_json(folder / "receipt.json")
    if (receipt["task"] != task or receipt["policy_sha256"] != owner["config_sha256"]
            or receipt["code_sha256"] != owner["code_sha256"]):
        raise ValueError(f"Incompatible mounted receipt: {folder.name}")
    direct = task.get("input_kind") == "mounted_flac"
    names = {"manifest.jsonl", "exclusions.jsonl"} if direct else {"manifest.jsonl", "exclusions.jsonl", "audio.tar"}
    if set(receipt["files"]) != names:
        raise ValueError(f"Unexpected receipt storage layout: {folder.name}")
    for name in sorted(names):
        path = folder / name
        expected = receipt["files"][name]
        if name == "audio.tar" and not path.is_file():
            continue
        if path.stat().st_size != expected["bytes"] or base.file_hash(path) != expected["sha256"]:
            raise ValueError(f"Saved shard checksum mismatch: {folder.name}/{name}")
    extracted = None
    if not direct and not (folder / "audio.tar").is_file():
        extracted = verify_virtual_tar(folder, base.records(folder / "manifest.jsonl"), receipt["files"]["audio.tar"],
                                       sum(receipt["retained_by_split"].values()))
        print(f"  Verified extracted archive: {folder.name}", flush=True)
    return receipt, extracted


def compatible_noise_plans(roots, plan, legacy_hashes):
    return [(root, other) for root, other in roots if other["group"] == "neyshekar"
            and other["config_sha256"] == plan["config_sha256"] and other["code_sha256"] == legacy_hashes]


def available(roots, plan, legacy_hashes, include_noise=False):
    tasks = {task["task_id"]: task for task in plan["tasks"]}
    noise_plans = compatible_noise_plans(roots, plan, legacy_hashes) if include_noise else []
    noise_tasks = {task["task_id"]: task for _, other in noise_plans for task in other["tasks"] if task["kind"] == "noise"}
    found, extracted = {}, {}
    candidates = [(root, other) for root, other in roots if other["group"] == plan["group"]
                  and other["config_sha256"] == plan["config_sha256"] and other["code_sha256"] == plan["code_sha256"]]
    candidates.extend(noise_plans)
    for root, owner in candidates:
        allowed = noise_tasks if owner["group"] == "neyshekar" else tasks
        owner_tasks = {task["task_id"]: task for task in owner["tasks"]}
        for folder in sorted((root / "shards").glob("*")):
            if folder.name not in allowed or folder.name not in owner_tasks or not (folder / "receipt.json").is_file():
                continue
            task = allowed[folder.name]
            if task != owner_tasks[folder.name]:
                raise ValueError("Saved task identity mismatch")
            print(f"Verifying saved shard {folder.name}", flush=True)
            receipt, index = verify_receipt(folder, task, owner)
            if folder.name in found:
                if receipt["files"] != found[folder.name][1]["files"]:
                    raise ValueError("Two mounted copies disagree for one task")
                continue
            found[folder.name] = (folder, receipt)
            if index is not None:
                extracted[folder] = index
    return found, extracted, set(noise_tasks)


def catalogue(root, roots, plan, legacy_hashes, mount):
    found, extracted, expected_noise = available(roots, plan, legacy_hashes, include_noise=plan["group"] == "librispeech")
    task_ids = {task["task_id"] for task in plan["tasks"]}
    speech, noise = [], []
    protected = {split: set() for split in SPLITS}
    raw_by_split, raw_by_official, excluded = Counter(), Counter(), Counter()
    excluded_decoded, excluded_declared, excluded_measured = Counter(), Counter(), Counter()
    provenance = Counter()
    for folder, receipt in found.values():
        task = receipt["task"]
        if task["kind"] == "noise":
            noise.extend(base.records(folder / "manifest.jsonl"))
            continue
        raw_by_split[task["split"]] += receipt["rows"]
        raw_by_official[task.get("official_split", task["split"])] += receipt["rows"]
        provenance[task.get("input_kind", "hf_parquet")] += receipt["rows"]
        excluded.update(receipt["excluded_by_reason"])
        excluded_decoded.update(receipt["excluded_decoded_seconds"])
        excluded_declared.update(receipt["excluded_declared_seconds"])
        excluded_measured.update(receipt["excluded_measured_rows"])
        for row in base.records(folder / "manifest.jsonl"):
            speech.append(row)
            protected[row["split"]].update((key, row[key]) for key in base.SPLIT_KEYS if row.get(key))
        for row in base.records(folder / "exclusions.jsonl"):
            protected[row["split"]].update((key, row[key]) for key in base.SPLIT_KEYS if row.get(key))
    selected, conflicts, conflict_seconds = base.deduplicate(speech, protected)
    unique_noise, _, _ = base.deduplicate(noise, {split: set() for split in SPLITS})
    noise_by_split = {split: sorted((row for row in unique_noise if row["split"] == split), key=lambda row: row["id"])
                      for split in SPLITS}
    noise_ready = bool(expected_noise) and expected_noise.issubset(found) and all(noise_by_split.values())
    out = root / f"catalog-{uuid.uuid4().hex[:12]}"
    out.mkdir()
    totals, speakers, sources = defaultdict(Counter), defaultdict(set), defaultdict(set)
    with (out / "PRIVATE-candidates.jsonl").open("w", encoding="utf-8") as stream:
        for row in selected:
            split = row["split"]
            totals[split]["rows"] += 1
            totals[split]["samples"] += row["num_samples"]
            if row.get("speaker_id"):
                speakers[split].add(row["speaker_id"])
            else:
                totals[split]["unknown_speaker_rows"] += 1
            sources[split].add(row["source_id"])
            row["noise_recipe"] = (base.noise_recipe(row, noise_by_split[split], plan["policy"]["seed"], plan["policy"]["snr_db"])
                                   if noise_ready and row["augmentation"] != "none" else None)
            base.write_row(stream, row)
    with (out / "PRIVATE-noise.jsonl").open("w", encoding="utf-8") as stream:
        for row in unique_noise:
            base.write_row(stream, row)
    previews = []
    if noise_ready:
        reader = MountedAudioReader({task: folder for task, (folder, _) in found.items()},
                                    {plan["mounted_input"]["kaggle_ref"]: mount}, extracted)
        noise_by_id = {row["id"]: row for row in unique_noise}
        for split in SPLITS:
            row = next((row for row in selected if row["split"] == split and row["noise_recipe"]), None)
            if row is not None:
                pcm, evidence = reader.variant(row, noise_by_id, noisy=True)
                (out / f"PRIVATE-{split}-noisy-preview.flac").write_bytes(base.flac_bytes(pcm))
                previews.append({"split": split, "duration": len(pcm) / base.SAMPLE_RATE,
                                 "target_snr_db": row["noise_recipe"]["snr_db"], **evidence})
    missing = sorted(task_ids - found.keys())
    parts = []
    for number, tasks in enumerate(plan["parts"], 1):
        complete = sum(task in found for task in tasks)
        parts.append({"part_index": number, "source_shards": len(tasks), "completed_shards": complete,
                      "complete": complete == len(tasks)})
    next_part = next((part["part_index"] for part in parts if not part["complete"]), None)
    spec = plan["policy"]["groups"][plan["group"]]
    expected = spec["expected_raw_rows"] if plan["group"] == "librispeech" else spec["expected_raw_rows_by_subset"][plan["subset"]]
    observed = {split: raw_by_split[split] for split in SPLITS}
    report = {"plan_id": plan["plan_id"], "group": plan["group"], "source_complete": not missing,
              "all_speech_splits_nonempty": all(totals[s]["rows"] > 0 for s in SPLITS),
              "mounted_input": plan["mounted_input"]["kaggle_ref"], "mounted_input_identity": "local file and reference hashes, not official byte equivalence",
              "raw_rows_by_source_kind": dict(provenance), "observed_raw_rows_by_official_split": dict(raw_by_official),
              "expected_raw_rows_by_official_split": plan["mounted_input"].get("expected_raw_rows"),
              "expected_raw_speech_rows": expected, "observed_raw_speech_rows": observed,
              "raw_speech_counts_match_card": observed == expected if not missing else None,
              "completed_tasks": sorted(task_ids & found.keys()), "missing_tasks": missing, "parts": parts,
              "next_part_index": next_part, "raw_speech_rows_in_completed_tasks": sum(raw_by_split.values()),
              "excluded_by_reason": dict(excluded), "excluded_decoded_seconds": dict(excluded_decoded),
              "excluded_declared_seconds": dict(excluded_declared), "excluded_measured_rows": dict(excluded_measured),
              "within_corpus_conflicts": dict(conflicts), "conflict_seconds": dict(conflict_seconds),
              "noise_bank_complete": noise_ready, "noise_by_split": {split: len(rows) for split, rows in noise_by_split.items()},
              "rendered_noise_previews": previews, "global_split_frozen": False,
              "natural_noise_review_required": plan["group"] == "gigaspeech",
              "split_candidates": {split: {**dict(totals[split]),
                                            "hours": totals[split]["samples"] / base.SAMPLE_RATE / 3600,
                                            "known_speakers": len(speakers[split]), "sources": len(sources[split])}
                                   for split in SPLITS},
              "manifests": {name: base.file_hash(out / name) for name in ("PRIVATE-candidates.jsonl", "PRIVATE-noise.jsonl")}}
    base.write_json(out / "dataset-review.json", report)
    # Keep the full receipt-derived report on disk, without dumping hundreds of task IDs into the notebook.
    print(json.dumps({key: value for key, value in report.items() if key not in ("completed_tasks", "missing_tasks")}, indent=2), flush=True)
    if next_part is not None:
        print(f"Next PART_INDEX = {next_part}. Preserve completed outputs and mount them before continuing.", flush=True)
    else:
        print("All planned parts are complete.", flush=True)
    print(f"Share only aggregate report: {out / 'dataset-review.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=("plan", "prepare", "catalog"), required=True)
    parser.add_argument("--group", choices=("librispeech", "gigaspeech"), required=True)
    parser.add_argument("--subset", choices=("xs", "s", "m"), default="s")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mounted-config", type=Path, required=True)
    parser.add_argument("--mount-override", default="")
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
    cfg = base.load_json(args.config)
    mounted = base.load_json(args.mounted_config)[args.group]
    mount = locate_dataset(args.inputs, mounted["kaggle_ref"], args.mount_override)
    print(f"Mounted input: {mount}", flush=True)
    legacy_hashes, hashes = hash_sources(args.mounted_config)
    token = os.environ.get("HF_TOKEN") if args.group == "gigaspeech" else False
    if args.group == "gigaspeech" and args.action == "prepare" and not token:
        raise RuntimeError("Add an approved Hugging Face read token as Kaggle Secret HF_TOKEN")
    roots = plan_roots(root, args.inputs, mount)
    subset = args.subset if args.group == "gigaspeech" else None
    matching = [p for _, p in roots if p["group"] == args.group and p["subset"] == subset
                and p["config_sha256"] == base.digest(base.canonical(cfg)) and p["code_sha256"] == hashes
                and p["source_budget_gib"] == args.source_budget_gib]
    if len({p["plan_id"] for p in matching}) > 1:
        raise ValueError("Multiple plans match. Mount only the intended plan's outputs.")
    plan_path = root / "cft-plan.json"
    if args.action == "plan":
        local = (make_libri_tasks(mount, root, cfg, mounted) if args.group == "librispeech"
                 else make_giga_test_tasks(mount, cfg, mounted))
        if matching:
            plan = matching[0]
            if local != [task for task in plan["tasks"] if "input_kind" in task]:
                raise ValueError("Mounted data differs from the saved plan; use the original input version")
        else:
            if args.group == "gigaspeech" and not token:
                raise RuntimeError("Add an approved Hugging Face read token before listing Dev/Train")
            plan = make_plan(cfg, mounted, args.group, args.subset, args.source_budget_gib, token, hashes, local)
        if plan_path.exists() and base.load_json(plan_path) != plan:
            raise ValueError("Existing output belongs to another plan. Use a fresh session.")
        if not plan_path.exists():
            base.write_json(plan_path, plan)
        print_plan(plan)
        return
    if not plan_path.is_file() or not matching:
        raise RuntimeError("Run section 3 to verify the mounted source and create/reuse the plan first")
    plan = base.load_json(plan_path)
    if plan != matching[0]:
        raise ValueError("The local and mounted plan differ")
    if args.action == "catalog":
        catalogue(root, roots, plan, legacy_hashes, mount)
        return
    if not 1 <= args.part <= len(plan["parts"]):
        raise ValueError("PART_INDEX is outside the saved plan")
    found, _, _ = available(roots, plan, legacy_hashes)
    tasks = {task["task_id"]: task for task in plan["tasks"]}
    part = plan["parts"][args.part - 1]
    print(f"Preparing part {args.part}/{len(plan['parts'])} | plan {plan['plan_id']}", flush=True)
    for number, task_id in enumerate(part, 1):
        task = tasks[task_id]
        if task_id in found:
            print(f"[{number}/{len(part)}] Reused verified task {task_id}", flush=True)
            continue
        kind = task.get("input_kind")
        print(f"[{number}/{len(part)}] {task['path']} ({kind or 'HF download'})", flush=True)
        base.ensure_space(root, int(args.reserve_gib * GIB) + 128 * 1024**2)
        if kind:
            prepare_local_task(task, plan, root, mount, mounted.get("workers", 1),
                               int(args.output_limit_gib * GIB), int(args.reserve_gib * GIB))
        else:
            if args.group != "gigaspeech" or task["split"] not in mounted["download_splits"]:
                raise ValueError("Download outside the approved mounted-input plan")
            base.prepare_task(task, plan, root, args.cache, token, int(args.output_limit_gib * GIB), int(args.reserve_gib * GIB))
    print("Selected part complete. Run the catalogue cell and Save Version with Files privately.", flush=True)


if __name__ == "__main__":
    main()
