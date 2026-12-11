"""Acquire the verified official archive and freeze private CV27 split manifests."""
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import tarfile
import time
from urllib.parse import urlsplit
import uuid

import yaml

from phase_common import BUILD_PATH, CFG, FA_PIN, ROOT, atomic, normalize_rows, normalize_text, read, rows
from phase_common import sha, verify, write, write_rows

DATA = CFG["data"]
DATASET = yaml.safe_load(BUILD_PATH.read_text())["dataset"]
PREFIX = f'{DATASET["release"]}/{DATASET["locale"]}'
EXPOSURE_PIN = ROOT / "configs/surt_pilot/exposure-inventory-v1.json"
KEYS = ("speaker_hash", "source_id", "source_id_sha256", "original_sha256", "waveform_sha256")
GATE_ITEMS = ("mp3_integrity", "cross_release_speakers", "prior_exposure",
              "reencoded_trimmed_duplicates", "historical_transfer")
TECHNICAL_GATE = "TECHNICAL_ONE_STEP"
EPOCH_GATE = "CV27_FIRST_EPOCH"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def acquire(path, token, receipt):
    import requests

    if path.exists():
        verify(path, DATASET["archive_sha256"])
        write(receipt, dict(status="verified_reuse", received_bytes=0, dataset=DATASET))
        return
    if not token:
        raise ValueError(f'No verified archive and Kaggle Secret {DATA["secret"]} is unavailable')
    if shutil.disk_usage(path.parent).free < DATASET["archive_bytes"] + DATA["free_bytes_with_archive"]:
        raise ValueError("Insufficient working disk for the full archive and preparation budget")
    deadline = time.monotonic() + DATA["acquisition_seconds"]
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    result = dict(status="incomplete", received_bytes=0, dataset=DATASET)
    hasher = hashlib.sha256()
    try:
        endpoint = f'https://mozilladatacollective.com/api/datasets/{DATASET["id"]}/download'
        with requests.Session() as session:
            with session.post(endpoint, headers={"Authorization": f"Bearer {token}"},
                              allow_redirects=False, timeout=(15, 60)) as response:
                if response.status_code != 200:
                    raise ValueError(f"MDC authorization failed with HTTP {response.status_code}")
                link = response.json()
            if (link["filename"] != DATASET["filename"]
                    or int(link["sizeBytes"]) != DATASET["archive_bytes"]
                    or link["checksum"] != DATASET["archive_sha256"]):
                raise ValueError("MDC authorization receipt differs from the release pin")
            location = urlsplit(link["downloadUrl"])
            if location.scheme != "https" or not location.hostname or location.username or location.password:
                raise ValueError("MDC did not return an HTTPS storage URL")
            with session.get(link["downloadUrl"], stream=True, allow_redirects=False,
                             timeout=(15, 60)) as response, partial.open("xb") as stream:
                if response.status_code != 200:
                    raise ValueError(f"MDC storage failed with HTTP {response.status_code}")
                for block in response.iter_content(chunk_size=4 * 1024**2):
                    result["received_bytes"] += len(block)
                    if time.monotonic() >= deadline or result["received_bytes"] > DATASET["archive_bytes"]:
                        raise ValueError("MDC response exceeded the time or pinned archive length")
                    hasher.update(block)
                    stream.write(block)
                stream.flush()
                os.fsync(stream.fileno())
        if result["received_bytes"] != DATASET["archive_bytes"] or hasher.hexdigest() != DATASET["archive_sha256"]:
            raise ValueError("Archive length or SHA-256 mismatch")
        os.link(partial, path)
        partial.unlink()
        result["status"] = "download_verified"
    except (requests.RequestException, KeyError) as error:
        # requests messages can include storage URLs and signed query strings.
        raise RuntimeError(f"MDC request failed ({type(error).__name__})") from None
    finally:
        write(receipt, result)


def metadata(archive, deadline):
    members = {f"{PREFIX}/{name}": split for split, name in DATA["split_members"].items()}
    tables = {}
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            if time.monotonic() >= deadline:
                raise TimeoutError("CV27 metadata scan exceeded its time budget")
            name = member.name.removeprefix("./")
            if name in members:
                split = members[name]
                if not member.isfile() or member.size > DATA["max_metadata_bytes"] or split in tables:
                    raise ValueError(f"Unexpected TSV archive member for {split}")
                with source.extractfile(member) as blob:
                    tables[split] = blob.read()
    if tables.keys() != DATA["split_members"].keys():
        raise ValueError("Expected official train.tsv, dev.tsv and test.tsv in the pinned locale directory")
    if (len(tables["train"]) != DATASET["member_bytes"]
            or hashlib.sha256(tables["train"]).hexdigest() != DATASET["member_sha256"]):
        raise ValueError("Official train.tsv differs from the tokenizer build's source")
    return tables


def selections(tables, sp):
    result = []
    for split, payload in tables.items():
        # Match the pinned CV27 tokenizer parser. Quotes in the transcript are
        # literal text and must not extend a field over subsequent TSV rows.
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""),
                                delimiter="\t", quoting=csv.QUOTE_NONE, strict=True)
        headers = reader.fieldnames or []
        if (len(set(headers)) != len(headers)
                or not {"client_id", "path", "sentence", "locale"}.issubset(headers)):
            raise ValueError(f"Missing or duplicate official TSV fields for {split}")
        count = 0
        for count, item in enumerate(reader, 1):
            if None in item or None in item.values() or item["locale"] != DATASET["locale"]:
                raise ValueError(f"Unexpected TSV structure or locale in {split} at line {reader.line_num}")
            clip = item.get("path") or ""
            speaker = (item.get("client_id") or "").strip()
            raw = item.get("sentence") or ""
            row = dict(split=split, tsv_row=count, source_id=clip, source_id_sha256=digest(clip),
                       text_original=raw, text_normalized=normalize_text(raw),
                       speaker_hash=digest("cv-client:" + speaker) if speaker else None)
            text, _ = normalize_rows([raw], keep_mixed_script=True)
            reason = None
            if (not clip.endswith(".mp3") or Path(clip).name != clip or "\\" in clip
                    or any(ord(char) < 32 for char in clip)):
                reason = "invalid_clip_path"
            elif not speaker:
                reason = "missing_speaker"
            elif not text:
                reason = "invalid_reference"
            else:
                ids = sp.encode(text[0], out_type=int)
                if not ids or 0 in ids or 1 in ids or len(ids) > DATA["max_label_pieces"]:
                    reason = "invalid_label_sequence"
                else:
                    row.update(labels=ids, unknown=ids.count(2))
            row["exclusion"] = reason
            result.append(row)
        if split == "train" and count != DATASET["expected_records"]:
            raise ValueError("Unexpected count in the pinned official train split")
        print(f"Parsed {split} TSV: {count:,} rows", flush=True)
    return result


def extract(archive, wanted, clips, deadline):
    clips.mkdir(parents=True, exist_ok=True)
    found = set()
    remaining = wanted.copy()
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            if time.monotonic() >= deadline:
                raise TimeoutError("CV27 extraction exceeded its time budget")
            path = Path(member.name.removeprefix("./"))
            if path.parent.as_posix() != f"{PREFIX}/clips" or path.name not in remaining:
                continue
            if not member.isfile() or not 0 < member.size <= DATA["max_clip_bytes"]:
                raise ValueError("Selected archive clip member type/size mismatch")
            if len(found) % 512 == 0 and shutil.disk_usage(clips).free < DATA["disk_floor_bytes"]:
                raise ValueError("Insufficient disk to extract selected CV27 clips")
            with source.extractfile(member) as blob:
                destination = clips / path.name
                if destination.exists():
                    if sha(destination) != hashlib.file_digest(blob, "sha256").hexdigest():
                        raise ValueError("Existing clip differs from the verified archive; use a fresh clip cache")
                else:
                    atomic(destination, lambda stream: shutil.copyfileobj(blob, stream))
            found.add(path.name)
            remaining.remove(path.name)
            if not remaining:
                break
    return found


def waveform(path):
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf

    with sf.SoundFile(path) as file:
        header_frames, rate = file.frames, file.samplerate
        # Read through EOF for eligible clips and detect a long clip safely.
        samples = file.read(int(DATA["max_clip_seconds"] * rate) + 1,
                            dtype="float32", always_2d=True)
    seconds = len(samples) / rate
    audio = dict(decoder_frames=header_frames, source_rate=rate, duration_seconds=seconds,
                 decoded_frames=len(samples), duration_is_lower_bound=seconds > DATA["max_clip_seconds"],
                 mp3_duration_discrepancy=len(samples) != header_frames)
    if not DATA["min_clip_seconds"] <= seconds <= DATA["max_clip_seconds"]:
        return None, dict(audio, exclusion="outside_clip_duration_budget")
    if not np.isfinite(samples).all() or not np.any(samples):
        return None, dict(audio, exclusion="nonfinite_or_silent_audio")
    mono = samples.mean(axis=1)
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        mono = resample_poly(mono, 16000 // divisor, rate // divisor)
    mono = mono.astype("<f4")
    if not np.isfinite(mono).all() or not np.any(mono):
        return None, dict(audio, exclusion="nonfinite_or_silent_audio")
    audio.update(waveform_sha256=hashlib.sha256(mono.tobytes()).hexdigest())
    return mono, audio


def summarize(records):
    summary = {}
    for split in DATA["split_members"]:
        items = [row for row in records if row["split"] == split]
        eligible = [row for row in items if not row.get("exclusion")]
        duration = sum(row["duration_seconds"] for row in eligible)
        summary[split] = dict(official_rows=len(items), included=len(eligible),
                              speakers=len({row["speaker_hash"] for row in eligible}),
                              measured_seconds=duration,
                              unknown_tokens=sum(row["unknown"] for row in eligible),
                              label_tokens=sum(len(row["labels"]) for row in eligible),
                              clips_with_unknown=sum(row["unknown"] > 0 for row in eligible),
                              mp3_duration_discrepancies=sum(row.get("mp3_duration_discrepancy", False)
                                                             for row in items),
                              exclusions=dict(Counter(row["exclusion"] for row in items if row["exclusion"])))
    return summary


def prepare(archive, clips, out, sp):
    import soundfile as sf

    started = time.monotonic()
    deadline = started + DATA["preparation_seconds"]
    verify(archive, DATASET["archive_sha256"])
    tables = metadata(archive, deadline)
    items = selections(tables, sp)
    wanted = {row["source_id"] for row in items if not row["exclusion"]}
    found = extract(archive, wanted, clips, deadline)

    def inspect(name):
        if time.monotonic() >= deadline:
            raise TimeoutError("CV27 audio inspection exceeded its time budget")
        path = clips / name
        original = sha(path)
        try:
            _, audio = waveform(path)
        except (RuntimeError, ValueError):
            audio = dict(exclusion="mp3_decode_failed")
        return name, dict(audio, original_sha256=original)

    with ThreadPoolExecutor(max_workers=4) as executor:
        inspected = dict(executor.map(inspect, sorted(found)))
    for row in items:
        if not row["exclusion"]:
            row.update(inspected.get(row["source_id"], dict(exclusion="archive_clip_missing")))
    ledger = out / "candidates.jsonl"
    write_rows(ledger, items)
    acquisition = out.parent / "acquire/acquisition.json"
    transfer = read(acquisition) if acquisition.is_file() else None
    if transfer and transfer["status"] == "incomplete":
        transfer = None
    write(out / "data-audit.json", dict(gate=CFG["initial_data_gate"], candidates_sha256=sha(ledger),
          archive_sha256=DATASET["archive_sha256"], release=DATASET["release"],
          tsv_sha256={split: hashlib.sha256(payload).hexdigest() for split, payload in tables.items()},
          decoder=dict(soundfile=sf.__version__, libsndfile=sf.__libsndfile_version__),
          acquisition=transfer, distinct_clips_inspected=len(inspected),
          inspected_clip_bytes=sum((clips / name).stat().st_size for name in found),
          elapsed_seconds=time.monotonic() - started,
          splits=summarize(items)))


def walk_records(value):
    if isinstance(value, dict):
        if value.get("usage_class") == "source_access_metadata_only":
            return
        if any(value.get(key) for key in KEYS):
            yield value
        for item in value.values():
            yield from walk_records(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk_records(item)


def approved_gate(receipt, candidate_sha256):
    gate = read(receipt)
    if (gate["decision"] != "APPROVED" or not gate["reviewer"].strip()
            or gate["candidates_sha256"] != candidate_sha256 or set(gate["items"]) != set(GATE_ITEMS)):
        raise ValueError("Data gate remains OPEN for these candidates")
    for key, item in gate["items"].items():
        allowed = {"resolved", "accepted_lower_bound"} if key == "historical_transfer" else {"resolved"}
        if item["status"] not in allowed or not item["decision_note"].strip():
            raise ValueError(f"Data gate remains OPEN: {key}")
        verify(receipt.parent / item["evidence_file"], item["evidence_sha256"])
    if gate["items"]["historical_transfer"]["status"] == "accepted_lower_bound" and (
        gate["items"]["historical_transfer"]["documented_lower_bound_bytes"] < 268173313
    ):
        raise ValueError("Historical accounting must preserve the reported lower bound")
    return gate


def frozen_receipt(path):
    receipt = read(path / "frozen.json")
    if (receipt["gate"] not in {"APPROVED", TECHNICAL_GATE, EPOCH_GATE}
            or receipt["tokenizer_sha256"] != FA_PIN["sha256"]):
        raise ValueError("Frozen split with a supported gate and the pinned Persian tokenizer is required")
    return receipt


def freeze(candidates, receipt, out, *, mini_ledgers=None, one_epoch=False):
    if (receipt is None) == (mini_ledgers is None):
        raise ValueError("Choose either the approved quality gate or the technical mini ledger directory")
    if one_epoch and mini_ledgers is None:
        raise ValueError("The first-epoch protocol requires the pinned mini ledger directory")
    candidate_sha256 = sha(candidates)
    audit = read(candidates.with_name("data-audit.json"))
    if (audit["candidates_sha256"] != candidate_sha256
            or audit["archive_sha256"] != DATASET["archive_sha256"]):
        raise ValueError("Candidate manifest differs from the verified CV27 audit")
    known_pins = {Path(item["path"]).name: item["sha256"] for item in read(EXPOSURE_PIN)["files"]}
    if mini_ledgers is not None:
        ledger_dir, ledgers = mini_ledgers, known_pins
        exclusion_ids, integrity_exclusions = set(), set()
        decision = dict(
            gate=EPOCH_GATE if one_epoch else TECHNICAL_GATE,
            quality_gate="OPEN",
            prior_exposure_scope="Exact speaker, source and audio matches against the three pinned mini ledgers",
            prior_exposure_ledgers=ledgers,
            limitations=[
                "Prior exposure outside the indexed mini ledgers has not been fully reconciled.",
                "Cross-release speaker ID continuity is unverified outside the observed exact clip matches.",
                "Re-encoded or trimmed duplicates and full independent MP3 integrity are unverified.",
                "Historical transfer accounting remains incomplete.",
            ],
        )
        decision["epoch_limit" if one_epoch else "optimizer_step_limit"] = 1
    else:
        gate = approved_gate(receipt, candidate_sha256)
        ledger_dir, ledgers = receipt.parent, gate["items"]["prior_exposure"]["ledgers"]
        supplied = {Path(path).name: digest for path, digest in ledgers.items()}
        if not known_pins.items() <= supplied.items():
            raise ValueError("Missing or changed known mini exposure ledgers")
        near = gate["items"]["reencoded_trimmed_duplicates"]
        findings = read(ledger_dir / near["evidence_file"])
        if (findings["candidates_sha256"] != candidate_sha256
                or findings["exposure_ledgers"] != ledgers
                or set(findings["scope"]) != {"train", "validation", "test", "prior_exposure"}
                or not findings["method"].strip()):
            raise ValueError("Re-encoded/trimmed duplicate evidence does not cover these inputs")
        integrity = read(ledger_dir / gate["items"]["mp3_integrity"]["evidence_file"])
        if integrity["candidates_sha256"] != candidate_sha256:
            raise ValueError("MP3 integrity evidence refers to different candidates")
        exclusion_ids = set(findings["exclude_rows"])
        integrity_exclusions = set(integrity["exclude_rows"])
        decision = dict(gate="APPROVED", gate_receipt_sha256=sha(receipt),
                        gate_item_status={key: item["status"] for key, item in gate["items"].items()})

    exposures = defaultdict(set)
    for path, expected in ledgers.items():
        for row in walk_records(read(verify(ledger_dir / path, expected))):
            for key in KEYS:
                if row.get(key):
                    exposures[key].add(row[key])

    items = rows(candidates)
    # An exact link to a prior clip also exposes the corresponding CV27
    # speaker's other recordings, including when client IDs changed.
    for row in items:
        if row.get("speaker_hash") and any(row.get(key) in exposures[key] for key in KEYS[1:]):
            exposures["speaker_hash"].add(row["speaker_hash"])
    identifiers = {f'{row["split"]}:{row["tsv_row"]}' for row in items}
    if not (exclusion_ids | integrity_exclusions) <= identifiers:
        raise ValueError("Review findings refer to unknown official rows")
    assigned = defaultdict(dict)
    seen = defaultdict(set)
    for split in ("train", "validation", "test"):
        for row in (item for item in items if item["split"] == split):
            values = [(key, row[key]) for key in KEYS if row.get(key)]
            foreign = [key for key, value in values if assigned[key].get(value, split) != split]
            exposed = [key for key, value in values if value in exposures[key]]
            for key, value in values:
                assigned[key].setdefault(value, split)
            if row["exclusion"]:
                continue
            row_id = f'{split}:{row["tsv_row"]}'
            if row_id in integrity_exclusions:
                row["exclusion"] = "reviewed_mp3_integrity"
            elif row_id in exclusion_ids:
                row["exclusion"] = "reviewed_reencoded_trimmed_duplicate"
            elif split != "train" and exposed:
                row["exclusion"] = "prior_exposure:" + ",".join(exposed)
            elif foreign:
                row["exclusion"] = "other_official_split:" + ",".join(foreign)
            elif any(value in seen[key] for key, value in values if key != "speaker_hash"):
                row["exclusion"] = "duplicate_clip"
            else:
                for key, value in values:
                    seen[key].add(value)
    manifests = {}
    chosen = {}
    frozen_keys = defaultdict(set)
    for split in DATA["split_members"]:
        records = [row for row in items if row["split"] == split and not row["exclusion"]]
        if not records:
            raise ValueError(f"No independent eligible clips remain for {split}")
        if split == "validation":
            records.sort(key=lambda row: digest(f'{CFG["seed"]}:{row["source_id"]}'))
            records = records[:DATA["validation_clips"]]
        for key in KEYS:
            values = {row[key] for row in records}
            if frozen_keys[key] & values or (split != "train" and exposures[key] & values):
                raise ValueError(f"Frozen split independence failed for {split}: {key}")
            frozen_keys[key].update(values)
        target = out / f"{split}.jsonl"
        write_rows(target, records)
        manifests[split] = sha(target)
        chosen[split] = dict(clips=len(records), measured_seconds=sum(row["duration_seconds"] for row in records),
                             speakers=len({row["speaker_hash"] for row in records}),
                             unknown_tokens=sum(row["unknown"] for row in records),
                             label_tokens=sum(len(row["labels"]) for row in records))
    write_rows(out / "exclusions.jsonl", (row for row in items if row["exclusion"]))
    write(out / "frozen.json", dict(**decision, candidates_sha256=candidate_sha256,
          archive_sha256=DATASET["archive_sha256"],
          tokenizer_sha256=FA_PIN["sha256"], clip_root_relative_paths=True,
          manifests=manifests, available=summarize(items), selected=chosen, source_audit=audit,
          exposure_key_counts={key: len(exposures[key]) for key in KEYS}))
