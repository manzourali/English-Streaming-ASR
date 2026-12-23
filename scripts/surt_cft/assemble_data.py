"""Audit the full CV27 release and assemble four CFT candidate groups on Kaggle.

The preceding notebooks' receipts and audio storage are retained. The candidate
catalogue fixes known split boundaries and records outstanding quality evidence.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import tarfile
import tempfile
import time
import uuid

import prepare_data as base
try:
    from streaming_asr.datasets.cft_mounted_audio import locate_dataset
    from streaming_asr.datasets.cft_assembly_audio import AssemblyAudioReader, decode_cv27_mp3
except ModuleNotFoundError:
    from cft_mounted_audio import locate_dataset
    from cft_assembly_audio import AssemblyAudioReader, decode_cv27_mp3

GIB = base.GIB
SPLITS = base.SPLITS


def source_hashes():
    sources = [Path(__file__), Path(base.__file__)]
    sources.extend(Path(sys.modules[obj.__module__].__file__) for obj in
                   (base.decode_pcm, locate_dataset, AssemblyAudioReader))
    return {path.name: base.file_hash(path) for path in sources}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_reader(path, total, progress_label):
    class Reader:
        def __init__(self):
            self.sha = hashlib.sha256()
            self.percent = -5
            self.stream = path.open("rb")

        def read(self, size):
            data = self.stream.read(size)
            self.sha.update(data)
            percent = int(self.stream.tell() * 100 / total)
            if percent >= self.percent + 5:
                self.percent = percent
                print(f"{progress_label} | compressed archive {percent}%", flush=True)
            return data

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.stream.close()

    return Reader()


def name_of(value):
    name = value.strip().removeprefix("./").removeprefix("clips/")
    require(name.endswith(".mp3") and Path(name).name == name and "\\" not in name, "Invalid CV27 clip name")
    return name


def tsv_rows(data, columns):
    csv.field_size_limit(16 * 1024**2)
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE, strict=True)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames)
                and set(columns) <= set(reader.fieldnames), "Unexpected CV27 TSV schema")
        for row in reader:
            require(None not in row and all(row[k] is not None for k in columns),
                    f"Malformed CV27 TSV row {reader.line_num}")
            yield reader.line_num, row


def archive_path(inputs, override, pin):
    if override:
        paths = [Path(override)]
    else:
        # Do not stat every FLAC of a mounted corpus when looking for one archive.
        paths = []
        for parent, directories, names in os.walk(inputs):
            directories[:] = [d for d in directories if d not in ("shards", "cv27-shards", "LibriSpeech")]
            if pin["filename"] in names:
                paths.append(Path(parent) / pin["filename"])
    require(len(paths) == 1 and paths[0].is_file(), "Attach one full CV27 archive or set CV27_OVERRIDE")
    require(paths[0].stat().st_size == pin["archive_bytes"], "CV27 archive size differs from its pin")
    return paths[0]


def read_cv_inventory(archive, pin):
    prefix = f"{pin['release']}/{pin['locale']}/"
    tables, audio, durations, hashes = {}, {}, {}, {}
    with hash_reader(archive, pin["archive_bytes"], "Inventory") as reader:
        with tarfile.open(fileobj=reader, mode="r|gz", bufsize=256*1024) as tar:
            for member in tar:
                path = member.name.removeprefix("./")
                if not path.startswith(prefix):
                    continue
                relative = path[len(prefix):]
                if relative in pin["tsv_sha256"]:
                    require(relative not in hashes and member.isfile() and member.size < 512*1024**2,
                            f"Unexpected metadata member: {relative}")
                    with tar.extractfile(member) as stream:
                        raw = stream.read()
                    hashes[relative] = base.digest(raw)
                    require(hashes[relative] == pin["tsv_sha256"][relative], f"CV27 TSV SHA mismatch: {relative}")
                    if relative == "clip_durations.tsv":
                        for _, row in tsv_rows(raw, ("clip", "duration[ms]")):
                            key = name_of(row["clip"])
                            try:
                                duration = float(row["duration[ms]"]) / 1000
                            except ValueError:
                                continue
                            if math.isfinite(duration) and duration > 0:
                                require(key not in durations or durations[key] == duration, "Conflicting CV27 duration")
                                durations[key] = duration
                    else:
                        split = relative[:-4]
                        records = {}
                        for number, row in tsv_rows(raw, ("path", "client_id", "sentence", "locale")):
                            key = name_of(row["path"])
                            require(row["locale"] == pin["locale"], "Unexpected CV27 locale")
                            speaker = row["client_id"].strip()
                            original = row["sentence"]
                            try:
                                normalized = base.normalize_reference(original, "fa")
                            except base.InvalidRecord:
                                normalized = None
                            value = {"name": key, "client_id": speaker, "text_original": original,
                                     "text_normalized": normalized, "tsv_row": number, "origin": relative}
                            if key in records:
                                require(all(records[key][k] == value[k] for k in ("client_id", "text_original")),
                                        "Conflicting duplicate CV27 TSV path")
                            else:
                                records[key] = value
                        require(len(records) == pin["expected_records"][split], f"Unexpected CV27 {split} row count")
                        tables[split] = records
                        print(f"{relative}: {len(records):,} distinct records", flush=True)
                    del raw
                elif relative.startswith("clips/") and relative.endswith(".mp3"):
                    key = name_of(relative)
                    require(member.isfile() and key not in audio and member.size <= pin["max_clip_bytes"],
                            "Unexpected CV27 audio member")
                    with tar.extractfile(member) as stream:
                        data = stream.read()
                    audio[key] = (base.digest(data), len(data)) if data else (None, 0)
        while reader.read(1024**2):
            pass
        require(reader.sha.hexdigest() == pin["archive_sha256"], "CV27 archive SHA-256 differs from pin")
    require(hashes == pin["tsv_sha256"] and len(audio) == pin["expected_mp3_members"], "Incomplete CV27 archive inventory")
    return tables, audio, durations


def select_cv_records(tables, audio, durations, pin):
    official = set().union(*(tables[s].keys() for s in SPLITS))
    require(len(official) == sum(len(tables[s]) for s in SPLITS), "Official CV27 split paths overlap")
    for split in SPLITS:
        for key, row in tables[split].items():
            other = tables["validated"].get(key)
            require(other and all(row[k] == other[k] for k in ("client_id", "text_normalized")),
                    "Official CV27 record differs from validated metadata")
    held_speakers = {row["client_id"] for s in ("dev", "test") for row in tables[s].values() if row["client_id"]}
    official_hashes = {audio[key][0] for key in official if key in audio and audio[key][0]}
    extra = tables["validated"].keys() - official
    owners, ambiguous = {}, set()
    for key in extra:
        sha = audio.get(key, (None, 0))[0]
        if sha and owners.setdefault(sha, tables["validated"][key]["client_id"]) != tables["validated"][key]["client_id"]:
            ambiguous.add(sha)
    rows = []
    for split, keys in [(s, sorted(tables[s])) for s in SPLITS] + [("validated", sorted(extra))]:
        for key in keys:
            record = tables[split][key]
            speaker = record["client_id"]
            sha, size = audio.get(key, (None, 0))
            effective_split = "train" if split == "validated" else split
            reason = None
            if not speaker:
                reason = "missing_client_id"
            elif effective_split == "train" and speaker in held_speakers:
                reason = "held_out_client_id"
            elif not sha:
                reason = "missing_or_empty_audio"
            elif split == "validated" and (sha in official_hashes or sha in ambiguous):
                reason = "validated_exact_official_or_ambiguous_audio"
            elif not record["text_normalized"]:
                reason = "invalid_normalized_reference"
            source_id = f"cv27:{key}"
            rows.append({**record, "id": source_id, "source_id": source_id,
                         "speaker_id": f"cv27:{base.digest(speaker.encode())}" if speaker else None,
                         "speaker_scope": "cv27_release_client_id", "split": effective_split,
                         "corpus": "cv27", "group": "FA-clean", "language": "fa", "kind": "speech",
                         "repo": pin["dataset_id"], "revision": pin["release"], "license": pin["license"],
                         "declared_seconds": durations.get(key), "original_sha256": sha, "original_bytes": size,
                         "pre_exclusion": reason, "quality_state": "cv27_clean_review_required"})
    return rows


def cft_roots(inputs, local):
    roots = [local]
    predecessor = local.parent / "assembly"
    if predecessor != local and (predecessor / "cv27-inventory.json").is_file():
        roots.append(predecessor)
    for parent, dirs, names in os.walk(inputs):
        if "cft-plan.json" in names or "cv27-inventory.json" in names:
            roots.append(Path(parent))
            dirs.clear()
        else:
            dirs[:] = [name for name in dirs if name not in ("LibriSpeech", "clips", "shards", "cv27-shards")]
    return roots


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            base.write_row(stream, row)


def inventory(root, roots, archive, cfg, policy):
    start = time.monotonic()
    pin = cfg["cv27"]
    config_sha = base.digest(base.canonical(cfg))
    policy_sha = base.digest(base.canonical(policy))
    hashes = source_hashes()
    recovery = cfg["cv27_decoder_recovery"]
    predecessor = None
    for folder in roots:
        report_path = folder / "cv27-inventory.json"
        if report_path.is_file():
            report = base.load_json(report_path)
            index = folder / "PRIVATE-cv27-index.jsonl"
            require(report["archive_sha256"] == pin["archive_sha256"] and report["policy_sha256"] == policy_sha
                    and base.file_hash(index) == report["index_sha256"], "Saved CV27 inventory differs")
            if base.digest(base.canonical(report)) == recovery["failed_inventory_sha256"]:
                require(report["index_sha256"] == recovery["verified_index_sha256"], "Old index differs from reviewed evidence")
                predecessor = (report, index)
                continue
            require(report["config_sha256"] == config_sha and report["code_sha256"] == hashes,
                    "Saved CV27 inventory belongs to another source version")
            print(f"Reused verified CV27 inventory: {folder}", flush=True)
            if folder != root and not (root / "cv27-inventory.json").exists():
                shutil.copyfile(index, root / index.name)
                base.write_json(root / report_path.name, report)
            return report, root / index.name
    if predecessor:
        report, index = predecessor
        target = root / index.name
        shutil.copyfile(index, target)
        require(base.file_hash(target) == recovery["verified_index_sha256"], "Recovered index SHA mismatch")
        report = {**report, "config_sha256": config_sha, "code_sha256": hashes,
                  "recovered_metadata_inventory_sha256": recovery["failed_inventory_sha256"]}
        base.write_json(root / "cv27-inventory.json", report)
        print("Reused verified CV27 metadata; the failed audio audit will not be reused.", flush=True)
        return report, target
    tables, audio, durations = read_cv_inventory(archive, pin)
    rows = select_cv_records(tables, audio, durations, pin)
    index = root / "PRIVATE-cv27-index.jsonl"
    temp = root / f".index-{uuid.uuid4().hex}.tmp"
    write_rows(temp, rows)
    os.replace(temp, index)
    counts, seconds = Counter(), Counter()
    for row in rows:
        reason = row["pre_exclusion"] or "audio_audit_pending"
        counts[reason] += 1
        seconds[reason] += row["declared_seconds"] or 0
    report = {"config_sha256": config_sha, "archive_sha256": pin["archive_sha256"],
              "policy_sha256": base.digest(base.canonical(policy)), "code_sha256": source_hashes(),
              "tsv_sha256": pin["tsv_sha256"], "index_sha256": base.file_hash(index),
              "rows": len(rows), "audio_members": len(audio), "preliminary_counts": dict(counts),
              "elapsed_seconds": time.monotonic() - start,
              "declared_seconds_by_status": dict(seconds)}
    base.write_json(root / "cv27-inventory.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report, index


def shard_files(folder, receipt, extension):
    """Revalidate manifests now, and require the original audio storage layout.

    Prior sources already validated their audio. Future reads check each clip's
    content hash. CV27 shard reuse additionally checks intact tar SHA-256.
    """
    for name in ("manifest.jsonl", "exclusions.jsonl"):
        path = folder / name
        spec = receipt["files"][name]
        require(path.is_file() and path.stat().st_size == spec["bytes"] and base.file_hash(path) == spec["sha256"],
                f"Shard metadata mismatch: {folder.name}/{name}")
    if "audio.tar" in receipt["files"]:
        archive = folder / "audio.tar"
        if archive.is_file():
            require(archive.stat().st_size == receipt["files"]["audio.tar"]["bytes"], f"Audio tar size mismatch: {folder.name}")
            if extension == ".mp3":
                require(base.file_hash(archive) == receipt["files"]["audio.tar"]["sha256"], "CV27 cached archive SHA mismatch")
        else:
            expected = {row["audio_member"] for row in base.records(folder / "manifest.jsonl")}
            names = []
            for _, _, files in os.walk(folder):
                names.extend(name for name in files if name.endswith(extension))
            require(len(names) == len(expected) and set(names) == expected, f"Incomplete extracted audio: {folder.name}")


def cv_shards(roots, inventory_sha, rejected_inventory_sha):
    shards, seen = {}, set()
    for root in roots:
        ignored = 0
        for folder in sorted((root / "cv27-shards").glob("cv27-*")):
            receipt = base.load_json(folder / "receipt.json")
            if receipt["inventory_sha256"] == rejected_inventory_sha:
                ignored += 1
                continue
            require(receipt["inventory_sha256"] == inventory_sha and receipt["shard_id"] == folder.name,
                    "CV27 shard belongs to a different inventory")
            if folder.name in shards:
                require(receipt == base.load_json(shards[folder.name] / "receipt.json"), "CV27 shard copies disagree")
                continue
            shard_files(folder, receipt, ".mp3")
            ids = [row["id"] for name in ("manifest.jsonl", "exclusions.jsonl") for row in base.records(folder / name)]
            require(len(ids) == receipt["rows"] and len(set(ids)) == len(ids) and not seen.intersection(ids),
                    "Duplicate or incomplete CV27 shard accounting")
            seen.update(ids)
            shards[folder.name] = folder
        if ignored:
            print(f"Preserved and ignored {ignored} shards from the failed MP3 decoder audit in {root}", flush=True)
    return shards, seen


def process_batch(root, items, inventory_sha, policy, cfg, max_output, reserve):
    start = time.monotonic()
    local = root / "cv27-shards"
    local.mkdir(exist_ok=True)
    shard_id = "cv27-" + uuid.uuid4().hex[:20]
    prior = sum(p.stat().st_size for p in local.glob("*/audio.tar"))
    temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=local))
    retained, excluded, attempted, decoded = 0, 0, 0, 0
    try:
        with (tarfile.open(temporary / "audio.tar", "w", format=tarfile.USTAR_FORMAT) as tar,
              (temporary / "manifest.jsonl").open("w", encoding="utf-8") as manifest,
              (temporary / "exclusions.jsonl").open("w", encoding="utf-8") as exclusions):
            for i, (row, raw) in enumerate(items):
                if i % 64 == 0:
                    base.ensure_space(root, reserve + 128*1024**2)
                row = dict(row)
                reason = row.pop("pre_exclusion")
                if raw and (not reason or row["split"] in ("test", "dev")):
                    attempted += 1
                    try:
                        _, facts = decode_cv27_mp3(raw, max_seconds=policy["max_seconds"])
                        decoded += 1
                        require(facts["original_sha256"] == row["original_sha256"], "CV27 MP3 SHA differs")
                        row.update(facts)
                        reason = reason or base.eligibility(row, policy)
                    except base.InvalidRecord as error:
                        reason = reason or str(error)
                if reason:
                    row["reason"] = reason
                    base.write_row(exclusions, row)
                    excluded += 1
                    continue
                contrast = None if row["low_energy_frame_dbfs_p10"] is None else row["rms_dbfs"] - row["low_energy_frame_dbfs_p10"]
                low, high = cfg["quality_proxy_db"]
                row["energy_contrast_db"] = contrast
                row["energy_contrast_band"] = ("unmeasured" if contrast is None else
                                               "low" if contrast < low else "middle" if contrast < high else "high")
                name = base.digest(row["id"].encode()) + ".mp3"
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(raw), 0o600
                projected = prior + tar.offset + 512 + ((len(raw)+511)//512)*512 + tarfile.RECORDSIZE
                if projected > max_output:
                    raise RuntimeError("CV27 output cap reached; save completed shards and resume in a fresh session")
                row.update(storage="cv27_mp3_tar", shard_id=shard_id, audio_member=name,
                           audio_offset=tar.offset + 512, audio_bytes=len(raw), max_seconds=policy["max_seconds"])
                tar.addfile(info, io.BytesIO(raw))
                base.write_row(manifest, row)
                retained += 1
        require(not attempted or decoded > 0, "Every attempted MP3 failed decoding in this shard; inspect the decoder before retrying")
        files = {name: {"bytes": (temporary / name).stat().st_size, "sha256": base.file_hash(temporary / name)}
                 for name in ("audio.tar", "manifest.jsonl", "exclusions.jsonl")}
        require(retained+excluded == len(items), "CV27 shard row accounting mismatch")
        first = next(base.records(temporary / "manifest.jsonl"), None)
        if first:
            AssemblyAudioReader({shard_id: temporary}, {}).read(first)
        receipt = {"shard_id": shard_id, "inventory_sha256": inventory_sha, "rows": len(items),
                   "elapsed_seconds": time.monotonic() - start,
                   "retained": retained, "excluded": excluded, "files": files}
        base.write_json(temporary / "receipt.json", receipt)
        temporary.rename(local / shard_id)
        print(f"Saved {shard_id}: {retained:,} retained, {excluded:,} excluded", flush=True)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def probe_cv_decoder(root, roots, archive, cfg, policy):
    """Compare the old and corrected decoder on real, train-only CV27 clips."""
    report, index = inventory(root, roots, archive, cfg, policy)
    per_origin = cfg["cv27_decoder_recovery"]["probe_clips_per_train_origin"]
    origins = ("train.tsv", "validated.tsv")
    candidates = {row["name"]: row for row in base.records(index)
                  if row["split"] == "train" and not row["pre_exclusion"] and row["origin"] in origins}
    results = {origin: {"attempted": 0, "legacy_errors": Counter(), "legacy_decoded": 0,
                        "corrected_errors": Counter(), "corrected_decoded": 0, "accepted": 0,
                        "header_differences": [], "duration_errors_ms": []} for origin in origins}
    prefix = f"{cfg['cv27']['release']}/{cfg['cv27']['locale']}/clips/"
    with tarfile.open(archive, "r|gz", bufsize=256*1024) as tar:
        for member in tar:
            name = member.name.removeprefix("./")
            if not name.startswith(prefix) or name[len(prefix):] not in candidates:
                continue
            row = candidates[name[len(prefix):]]
            result = results[row["origin"]]
            if result["attempted"] >= per_origin:
                continue
            with tar.extractfile(member) as stream:
                raw = stream.read()
            require(len(raw) == row["original_bytes"] and base.digest(raw) == row["original_sha256"], "Probe MP3 hash mismatch")
            result["attempted"] += 1
            try:
                base.decode_pcm(raw, max_seconds=policy["max_seconds"])
                result["legacy_decoded"] += 1
            except base.InvalidRecord as error:
                result["legacy_errors"][str(error)] += 1
            try:
                _, facts = decode_cv27_mp3(raw, max_seconds=policy["max_seconds"])
                result["corrected_decoded"] += 1
                result["header_differences"].append(facts["mp3_header_frame_difference"])
                if row["declared_seconds"] is not None:
                    result["duration_errors_ms"].append(abs(facts["duration"] - row["declared_seconds"]) * 1000)
                reason = base.eligibility({**row, **facts}, policy)
                if reason:
                    result["corrected_errors"][reason] += 1
                else:
                    result["accepted"] += 1
            except base.InvalidRecord as error:
                result["corrected_errors"][str(error)] += 1
            if all(item["attempted"] >= per_origin for item in results.values()):
                break
    passed = all(item["attempted"] == per_origin and item["accepted"] > 0 for item in results.values())
    for item in results.values():
        differences = item.pop("header_differences")
        errors = item.pop("duration_errors_ms")
        item["header_frame_mismatches"] = sum(value != 0 for value in differences)
        item["max_abs_frame_difference"] = max((abs(value) for value in differences), default=None)
        item["median_abs_declared_duration_error_ms"] = statistics.median(errors) if errors else None
        item["max_abs_declared_duration_error_ms"] = max(errors, default=None)
    evidence = {"audit_sha256": base.digest(base.canonical(report)), "sample_policy": "first eligible train clips per origin in archive order",
                "clips_per_origin": per_origin, "results": results, "passed": passed, "test_scored": False}
    path = root / f"cv27-decoder-probe-{uuid.uuid4().hex[:12]}.json"
    base.write_json(path, evidence)
    print(json.dumps(evidence, indent=2), flush=True)
    print(f"Share only aggregate probe report: {path}", flush=True)
    require(passed, "Corrected decoder probe did not retain a valid clip from each train origin")


def prepare_cv(root, roots, archive, cfg, policy, max_output, reserve):
    report, index = inventory(root, roots, archive, cfg, policy)
    audit_sha = base.digest(base.canonical(report))
    require(any(base.load_json(path).get("passed") is True and base.load_json(path).get("audit_sha256") == audit_sha
                for folder in roots for path in folder.glob("cv27-decoder-probe-*.json")),
            "Run section 4B and confirm the MP3 decoder probe before full audio preparation")
    _, completed = cv_shards(roots, audit_sha, cfg["cv27_decoder_recovery"]["failed_inventory_sha256"])
    rows = {row["name"]: row for row in base.records(index)}
    require(completed <= {row["id"] for row in rows.values()}, "Unexpected completed CV27 item")
    pending = {key: row for key, row in rows.items() if row["id"] not in completed}
    total = len(rows)
    start = time.monotonic()
    print(f"CV27 {len(completed):,}/{total:,} already audited and {len(pending):,} remaining", flush=True)
    batch = []
    batch_bytes = 0
    def append(row, data):
        nonlocal batch_bytes
        if batch and batch_bytes + len(data) > 128*1024**2:
            process_batch(root, batch, audit_sha, policy, cfg, max_output, reserve)
            batch.clear()
            batch_bytes = 0
        batch.append((row, data))
        batch_bytes += len(data)
        if len(batch) >= cfg["cv27"]["chunk_rows"]:
            process_batch(root, batch, audit_sha, policy, cfg, max_output, reserve)
            batch.clear()
            batch_bytes = 0
            done = total - len(pending)
            print(f"CV27 {done:,}/{total:,} | elapsed {time.monotonic()-start:.0f} s", flush=True)
    for key in list(pending):
        row = pending[key]
        # All official held-out audio is still decoded when present. Their raw
        # and waveform keys protect against cross-split matches even on rejection.
        if row["pre_exclusion"] and (row["split"] == "train" or not row["original_sha256"]):
            pending.pop(key)
            append(row, b"")
    prefix = f"{cfg['cv27']['release']}/{cfg['cv27']['locale']}/clips/"
    if pending:
        with tarfile.open(archive, "r|gz", bufsize=256*1024) as tar:
            for member in tar:
                name = member.name.removeprefix("./")
                if not name.startswith(prefix):
                    continue
                key = name[len(prefix):]
                if key not in pending:
                    continue
                row = pending.pop(key)
                with tar.extractfile(member) as stream:
                    data = stream.read()
                require(len(data) == row["original_bytes"] and base.digest(data) == row["original_sha256"],
                        "CV27 bytes changed after inventory")
                append(row, data)
                if not pending:
                    break
    require(not pending, "Candidate audio missing from verified CV27 input")
    if batch:
        process_batch(root, batch, audit_sha, policy, cfg, max_output, reserve)
    print(f"CV27 audio audit complete: {total:,} metadata records accounted for", flush=True)


def load_upstream(roots, cfg, policy):
    """Use exactly the three user-reviewed catalogues and all their task receipts."""
    plans, reports, catalogues, shard_paths = {}, {}, {}, {}
    for group, pin in cfg["upstream"].items():
        matching = []
        for folder in roots:
            path = folder / "cft-plan.json"
            if not path.is_file():
                continue
            plan = base.load_json(path)
            if plan.get("plan_id") != pin["plan_id"]:
                continue
            base.check_plan(plan)
            require(plan["group"] == group and plan["config_sha256"] == base.digest(base.canonical(policy)),
                    f"Unexpected policy for {group}")
            matching.append((folder, plan))
        require(matching, f"Attach the final prepared {group} output (plan {pin['plan_id']})")
        candidates = []
        for folder, plan in matching:
            for path in sorted(folder.glob("catalog-*/dataset-review.json")):
                report = base.load_json(path)
                if (report.get("plan_id") == pin["plan_id"] and report.get("source_complete") is True
                        and report.get("manifests") == pin["manifests"]):
                    require(base.file_hash(path) == pin["review_sha256"], f"{group} report differs from the reviewed report")
                    require(report["raw_speech_counts_match_card"] and report["observed_raw_speech_rows"] == pin["expected_raw_rows"],
                            f"Unexpected raw counts in {group}")
                    for name, sha in pin["manifests"].items():
                        require(base.file_hash(path.parent / name) == sha, f"{group} catalogue checksum mismatch: {name}")
                    candidates.append((path, report))
        require(candidates, f"Attach the final reviewed {group} catalogue, not a partial report")
        report_path, report = candidates[0]
        plan = matching[0][1]
        require(all(other == plan for _, other in matching), f"Mounted {group} plans disagree")
        tasks = {task["task_id"]: task for task in plan["tasks"]}
        require(len(tasks) == pin["expected_tasks"] and set(report["completed_tasks"]) == set(tasks),
                f"Unexpected task coverage in {group}")
        found = {}
        for folder, _ in matching:
            for task_id, task in tasks.items():
                path = folder / "shards" / task_id
                if not (path / "receipt.json").is_file():
                    continue
                receipt = base.load_json(path / "receipt.json")
                require(receipt["task"] == task and receipt["policy_sha256"] == plan["config_sha256"]
                        and receipt["code_sha256"] == plan["code_sha256"], f"Invalid {group} receipt {task_id}")
                if task_id in found:
                    require(receipt["files"] == base.load_json(found[task_id] / "receipt.json")["files"], "Mounted shard copies disagree")
                    continue
                print(f"Verifying {group} metadata and audio layout {task_id}", flush=True)
                shard_files(path, receipt, ".flac")
                found[task_id] = path
        require(set(found) == set(tasks), f"Missing {len(tasks)-len(found)} {group} shards; attach all completed parts")
        plans[group], reports[group], catalogues[group] = plan, report, report_path.parent
        shard_paths.update(found)
        print(f"Verified {group}: {len(found)} source tasks and pinned catalogue", flush=True)
    require(reports["neyshekar"]["noise_bank_complete"] and reports["librispeech"]["noise_bank_complete"],
            "The reviewed MUSAN bank is incomplete")
    require(cfg["upstream"]["neyshekar"]["manifests"]["PRIVATE-noise.jsonl"] ==
            cfg["upstream"]["librispeech"]["manifests"]["PRIVATE-noise.jsonl"], "Reviewed noise banks differ")
    return plans, reports, catalogues, shard_paths


def add_protection(protected, row):
    if row.get("split") in SPLITS:
        protected[row["split"]].update((key, row[key]) for key in base.SPLIT_KEYS if row.get(key))


def group_statistics(rows):
    totals, speakers, sources, bases = defaultdict(Counter), defaultdict(set), defaultdict(set), defaultdict(set)
    for row in rows:
        key = (row["group"], row["split"])
        stat = totals[key]
        stat["rows"] += 1
        stat["samples"] += row["num_samples"]
        stat[f"condition_{row['condition']}"] += 1
        stat[f"quality_{row['quality_state']}"] += 1
        if row.get("speaker_id"):
            speakers[key].add(row["speaker_id"])
        else:
            stat["unknown_speaker_rows"] += 1
        sources[key].add(row["source_id"])
        bases[key].add(row["base_id"])
        if row["shared_prompt_with_heldout"]:
            stat["train_rows_with_shared_heldout_prompt"] += 1
    return {group: {split: {**dict(totals[group, split]), "hours": totals[group, split]["samples"] / base.SAMPLE_RATE / 3600,
                            "known_speakers": len(speakers[group, split]), "sources": len(sources[group, split]),
                            "unique_base_ids": len(bases[group, split])} for split in SPLITS}
            for group in ("FA-clean", "FA-noisy", "EN-clean", "EN-noisy")}


def variant(row, group, condition, recipe=None):
    data = {**row, "base_id": row["id"], "group": group, "condition": condition, "noise_recipe": recipe}
    if condition == "synthetic":
        data["id"] = row["id"] + "#musan"
    return data


def fixed_review(rows, cfg, seed):
    """Deterministic train/dev review with one source per first selection round."""
    selected = []
    for group in ("FA-clean", "FA-noisy", "EN-clean", "EN-noisy"):
        for split in ("train", "dev"):
            for condition in ("clean", "synthetic", "natural"):
                block = [row for row in rows if row["group"] == group and row["split"] == split and row["condition"] == condition]
                block.sort(key=lambda row: base.digest(f"{seed}:{row['id']}".encode()))
                seen, first, rest = set(), [], []
                for row in block:
                    # GigaSpeech currently provides no usable speaker IDs.
                    identity = row.get("speaker_id") or row["source_id"]
                    (rest if identity in seen else first).append(row)
                    seen.add(identity)
                selected.extend((first + rest)[:cfg["review_samples_per_group_split"]])
    return selected


def assemble(root, roots, cfg, policy, libri_mount):
    start = time.monotonic()
    inventory_report = base.load_json(root / "cv27-inventory.json")
    index = root / "PRIVATE-cv27-index.jsonl"
    require(base.file_hash(index) == inventory_report["index_sha256"], "CV27 inventory checksum mismatch")
    cv_paths, seen = cv_shards(roots, base.digest(base.canonical(inventory_report)),
                              cfg["cv27_decoder_recovery"]["failed_inventory_sha256"])
    require(len(seen) == inventory_report["rows"], f"CV27 audio audit incomplete: {len(seen)}/{inventory_report['rows']}")
    plans, reports, catalogues, paths = load_upstream(roots, cfg, policy)
    paths.update(cv_paths)
    protected = {split: set() for split in SPLITS}
    candidates, metadata_exclusions = [], Counter()
    excluded_measured_seconds, excluded_declared_seconds, excluded_measured_rows = Counter(), Counter(), Counter()
    cv_quality_bands, cv_origin = Counter(), Counter()
    cv_origin_samples, cv_origin_speakers = Counter(), defaultdict(set)
    cv_decoder_stats = defaultdict(Counter)
    # Protect every known held-out identity including audio omitted from a
    # previous source catalogue, plus the full CV27 audit index.
    for row in base.records(index):
        add_protection(protected, row)
    for folder in paths.values():
        for name in ("manifest.jsonl", "exclusions.jsonl"):
            for row in base.records(folder / name):
                if row.get("kind") != "noise":
                    add_protection(protected, row)
                if folder.name in cv_paths:
                    if row.get("decoder") == "cv27_mp3_actual_frames_v2":
                        cv_decoder_stats[row["origin"]]["decoded_rows"] += 1
                        if row["mp3_header_frame_difference"]:
                            cv_decoder_stats[row["origin"]]["header_frame_mismatches"] += 1
                    if name == "manifest.jsonl":
                        candidates.append(row)
                        cv_quality_bands[row["energy_contrast_band"]] += 1
                        cv_origin[row["origin"]] += 1
                        cv_origin_samples[row["origin"]] += row["num_samples"]
                        if row["speaker_id"]:
                            cv_origin_speakers[row["origin"]].add(row["speaker_id"])
                    else:
                        metadata_exclusions[row["reason"]] += 1
                        if row.get("duration") is not None:
                            excluded_measured_seconds[row["reason"]] += row["duration"]
                            excluded_measured_rows[row["reason"]] += 1
                        if row.get("declared_seconds") is not None:
                            excluded_declared_seconds[row["reason"]] += row["declared_seconds"]
    for group, directory in catalogues.items():
        for row in base.records(directory / "PRIVATE-candidates.jsonl"):
            require(row["shard_id"] in paths, "A pinned catalogue references missing audio")
            candidates.append({**row, "corpus": group})
    # Select before expanding augmentation so a clean/noisy pair cannot leak
    # across splits or double count the pool of original recordings.
    heldout_texts = {(row["language"], row["text_normalized"]) for row in candidates if row["split"] in ("dev", "test")}
    selected, conflicts, conflict_seconds = base.deduplicate(candidates, protected)
    selected_cv_origin, selected_cv_samples = Counter(), Counter()
    selected_cv_speakers = defaultdict(set)
    for row in selected:
        if row["corpus"] == "cv27":
            selected_cv_origin[row["origin"]] += 1
            selected_cv_samples[row["origin"]] += row["num_samples"]
            if row["speaker_id"]:
                selected_cv_speakers[row["origin"]].add(row["speaker_id"])
    noise = list(base.records(catalogues["neyshekar"] / "PRIVATE-noise.jsonl"))
    require(len(noise) == 911 and all(row["shard_id"] in paths for row in noise), "Incomplete pinned noise bank")
    noise_splits = {split: sorted((row for row in noise if row["split"] == split), key=lambda row: row["id"]) for split in SPLITS}
    require(all(noise_splits.values()), "MUSAN lacks one noise split")
    variants, unique_stats = [], defaultdict(Counter)
    for row in selected:
        row["shared_prompt_with_heldout"] = row["split"] == "train" and (row["language"], row["text_normalized"]) in heldout_texts
        unique_stats[row["corpus"]][row["split"]] += row["num_samples"]
        if row["corpus"] == "cv27":
            variants.append(variant(row, "FA-clean", "clean"))
        elif row["corpus"] == "gigaspeech":
            variants.append(variant(row, "EN-noisy", "natural"))
        else:
            recipe = base.noise_recipe(row, noise_splits[row["split"]], policy["seed"], policy["snr_db"])
            require(recipe == row["noise_recipe"], "A saved MUSAN assignment differs from the pinned recipe")
            if row["corpus"] == "librispeech":
                variants.append(variant(row, "EN-clean", "clean"))
                variants.append(variant(row, "EN-noisy", "synthetic", recipe))
            else:
                variants.append(variant(row, "FA-noisy", "synthetic", recipe))
    require(len({row["id"] for row in variants}) == len(variants), "Duplicate catalogue variant ID")
    # Check all known primary identities after augmentation. All variants of a
    # base item stay within its original official split.
    keys = {split: set() for split in SPLITS}
    for row in variants:
        keys[row["split"]].update((key, row[key]) for key in (*base.SPLIT_KEYS, "base_id") if row.get(key))
    require(not any(keys[a] & keys[b] for i, a in enumerate(SPLITS) for b in SPLITS[i+1:]),
            "Cross-split identity remains after catalogue assembly")
    stats = group_statistics(variants)
    missing_groups = [f"{g}/{s}" for g in stats for s in SPLITS if not stats[g][s].get("rows", 0)]
    require(not missing_groups, f"Four-group assembly is incomplete; empty group/splits: {', '.join(missing_groups)}")
    out = root / f"assembly-{uuid.uuid4().hex[:12]}"
    out.mkdir()
    variants.sort(key=lambda row: (SPLITS.index(row["split"]), row["group"], row["id"]))
    for name, rows in [("PRIVATE-unified-candidates.jsonl", variants), ("PRIVATE-noise.jsonl", noise),
                       ("PRIVATE-review-queue.jsonl", fixed_review(variants, cfg, policy["seed"]))]:
        write_rows(out / name, rows)
    # The private locator is a hint for this session. Future sessions resolve
    # folders using the stable shard IDs and original LibriSpeech input.
    base.write_json(out / "PRIVATE-shard-locations.json", {key: str(path) for key, path in paths.items()})
    reader = AssemblyAudioReader(paths, {"victorling/librispeech-clean": libri_mount})
    noise_by_id = {row["id"]: row for row in noise}
    previews = []
    preview_dir = out / "PRIVATE-previews"
    preview_dir.mkdir()
    for group in ("FA-clean", "FA-noisy", "EN-clean", "EN-noisy"):
        for condition in ("clean", "synthetic", "natural"):
            row = next((row for row in variants if row["group"] == group and row["condition"] == condition and row["split"] == "dev"), None)
            if row:
                pcm, evidence = reader.render(row, noise_by_id)
                name = f"{group}-{condition}.flac"
                (preview_dir / name).write_bytes(base.flac_bytes(pcm))
                previews.append({"group": group, "condition": condition, "samples": len(pcm),
                                 "waveform_sha256": base.digest(pcm.astype("<i2").tobytes()), "noise": evidence})
    report = {"attempt": out.name, "cv27_inventory": inventory_report, "code_sha256": source_hashes(),
              "python": sys.version, "versions": {name: importlib.metadata.version(name) for name in
                                                    ("numpy", "scipy", "soundfile", "pyarrow", "huggingface_hub")},
              "upstream_plans": {g: p["plan_id"] for g, p in plans.items()},
              "upstream_review_sha256": {g: cfg["upstream"][g]["review_sha256"] for g in plans},
              "assembly_elapsed_seconds": time.monotonic() - start,
              "working_free_bytes": shutil.disk_usage(root).free,
              "upstream_reviewed_manifest_sha256": {g: r["manifests"] for g, r in reports.items()},
              "cv27_audio_accounted_rows": len(seen), "cv27_audio_shards": len(cv_paths),
              "cv27_technical_retained_by_origin_before_global_dedup": {name: {"rows": count,
                   "hours": cv_origin_samples[name]/base.SAMPLE_RATE/3600, "speaker_ids": len(cv_origin_speakers[name])}
                   for name, count in cv_origin.items()},
              "cv27_retained_by_origin_after_global_dedup": {name: {"rows": count,
                   "hours": selected_cv_samples[name]/base.SAMPLE_RATE/3600, "speaker_ids": len(selected_cv_speakers[name])}
                   for name, count in selected_cv_origin.items()},
              "cv27_energy_contrast_bands_before_global_dedup": dict(cv_quality_bands),
              "cv27_decoder_diagnostics_by_origin": {name: dict(counter) for name, counter in cv_decoder_stats.items()},
              "cv27_exclusions_by_reason": dict(metadata_exclusions), "cv27_excluded_measured_seconds": dict(excluded_measured_seconds),
              "cv27_excluded_measured_rows": dict(excluded_measured_rows), "cv27_excluded_declared_seconds": dict(excluded_declared_seconds),
              "base_rows_selected": len(selected), "variant_rows": len(variants), "global_conflicts": dict(conflicts),
              "global_conflict_seconds": dict(conflict_seconds), "known_exact_identity_splits_disjoint": True,
              "unique_base_hours_by_corpus": {corpus: {s: count/base.SAMPLE_RATE/3600 for s, count in counter.items()}
                                              for corpus, counter in unique_stats.items()},
              "group_candidates": stats, "all_groups_splits_nonempty": all(stats[g][s].get("rows", 0) > 0 for g in stats for s in SPLITS),
              "noise_bank_complete": True, "noise_count": len(noise), "previews": previews,
              "prompt_overlap_policy": cfg["prompt_overlap_policy"], "global_split_frozen": False,
              "ready_for_training": False, "quality_review_required": ["CV27 clean condition", "GigaSpeech single speaker and audible noise",
                                                                        "fixed held-out references and prompt overlap"],
              "limitations": ["Exact file and normalized waveform hashes and release-scoped speaker/source IDs only; re-encoded or trimmed duplicates and cross-corpus speaker identities remain unverified.",
                              "Previous Persian checkpoints are not parents of this lineage; historical experiment exposure beyond documented split IDs is not established.",
                              "Upstream prepared audio was verified by its original notebooks. This assembly rechecks pinned manifests, receipts, layout and selected waveform reads.",
                              "Energy contrast is a quality proxy, not a measured SNR or single-speaker proof.",
                              "GigaSpeech natural-noise examples remain candidates; no usable speaker IDs were reported.",
                              "No model inference, training, tokenizer fitting or Test scoring occurred."],
              "manifests": {name: base.file_hash(out / name) for name in ("PRIVATE-unified-candidates.jsonl", "PRIVATE-noise.jsonl", "PRIVATE-review-queue.jsonl")}}
    base.write_json(out / "assembly-review.json", report)
    print(json.dumps({"group_candidates": stats, "global_conflicts": dict(conflicts),
                      "unique_base_hours_by_corpus": report["unique_base_hours_by_corpus"],
                      "global_split_frozen": False}, indent=2), flush=True)
    print(f"Share only aggregate report: {out / 'assembly-review.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=("inputs", "inventory", "probe", "prepare", "assemble"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--archive-override", default="")
    parser.add_argument("--libri-override", default="")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output-limit-gib", type=float, required=True)
    parser.add_argument("--reserve-gib", type=float, required=True)
    args = parser.parse_args()
    require(args.output_limit_gib > 0 and args.reserve_gib > 0, "Disk limits must be positive")
    cfg, policy = base.load_json(args.config), base.load_json(args.policy)
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    roots = cft_roots(args.inputs, root)
    archive = archive_path(args.inputs, args.archive_override, cfg["cv27"])
    libri_mount = locate_dataset(args.inputs, "victorling/librispeech-clean", args.libri_override)
    if args.action == "inputs":
        load_upstream(roots, cfg, policy)
        print(f"Verified prepared sources; CV27 archive at {archive} ({archive.stat().st_size:,} bytes)", flush=True)
    elif args.action == "inventory":
        inventory(root, roots, archive, cfg, policy)
    elif args.action == "probe":
        probe_cv_decoder(root, roots, archive, cfg, policy)
    elif args.action == "prepare":
        prepare_cv(root, roots, archive, cfg, policy, int(args.output_limit_gib * GIB), int(args.reserve_gib * GIB))
    else:
        # Reuse an inventory mounted from a previous session if needed.
        inventory(root, roots, archive, cfg, policy)
        assemble(root, roots, cfg, policy, libri_mount)


if __name__ == "__main__":
    main()
