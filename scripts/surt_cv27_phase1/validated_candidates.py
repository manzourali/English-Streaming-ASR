"""Build private, provisional CV27 speaker-expansion inputs, without fitting a model."""
import base64
import shutil
import statistics
from importlib.metadata import version

from sentencepiece import sentencepiece_model_pb2 as pb
import sentencepiece as spm
import soundfile as sf


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Hash mismatch for {path.name}")
    return path


def select_paths(tables, times, audio, cfg):
    official = set().union(*(tables[k] for k in SPLITS))
    speakers = {owner for split in SPLITS for owner, _ in tables[split].values()}
    held_text = {text for k in ("dev", "test") for _, text in tables[k].values()}
    train_text = {text for _, text in tables["train"].values()}
    validated = tables["validated"]
    chosen = {key for key, (owner, text) in validated.items()
              if key not in official and owner and owner not in speakers and text and text not in held_text}
    totals = summarize(validated, chosen, times)
    if (len(official) != cfg["official_clips"] or totals["clips"] != cfg["expected_clips"]
            or totals["speakers"] != cfg["expected_speakers"] or totals["hours"] != cfg["expected_hours"]
            or any(validated[k][1] not in train_text for k in chosen)):
        raise ValueError("The speaker and prompt cohort differs from inventory.pkvvyuk3")
    hashes = {audio[k] for k in chosen}
    if (None in hashes or len(hashes) != len(chosen) or hashes.intersection(audio[k] for k in official)
            or any(not cfg["release"]["minimum_seconds"] <= times[k] / 1000 <= cfg["release"]["maximum_seconds"] for k in chosen)):
        raise ValueError("Unexpected duplicate or duration in the audited cohort")
    return official, chosen, totals


def mini_keys(override, ledgers):
    root = Path(override) if override else Path("/kaggle/input")
    keys = {key: set() for key in KEYS}
    verified = {}
    for name, expected in ledgers.items():
        for path in root.rglob(name):
            if not path.is_file() or path.stat().st_size > 64*1024**2:
                continue
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() == expected:
                verified[name] = expected
                for item in walk_records(json.loads(raw)):
                    for key in KEYS:
                        if item.get(key):
                            keys[key].add(item[key])
                break
    if (override or verified) and verified != ledgers:
        raise ValueError("Incomplete mini input. Attach all three original ledgers or check MINI_ROOT.")
    print("Verified mini ledgers", len(verified), "/ 3", flush=True)
    return keys, verified


def candidate_rows(raw, chosen, sp):
    # Reuse the official parser, keeping only the selected lines in memory.
    stream = io.BytesIO(raw)
    header = stream.readline()
    column = header.decode("utf-8-sig").rstrip("\r\n").split("\t").index("path")
    wanted = {name.encode() for name in chosen}
    selected = io.BytesIO()
    selected.write(header)
    positions = {}
    for index, line in enumerate(stream, 1):
        field = line.split(b"\t", column + 1)[column]
        if field in wanted:
            selected.write(line)
            positions[field.decode()] = index
    result = selections({"validated": selected.getvalue()}, sp)
    if set(positions) != chosen or len(result) != len(chosen):
        raise ValueError("Unexpected rows in the selected validated subset")
    for row in result:
        row.update(tsv_row=positions[row["source_id"]], origin="validated.tsv", split="train_candidate")
    return result


def inspect_audio(archive, out, official, chosen, audio, sp, cfg, deadline):
    prefix = cfg["release"]["release"] + "/fa/"
    pending = official | chosen
    total = len(pending)
    known_pcm, failures, facts, records = set(), Counter(), {}, None
    print(f"Checking waveforms for {total:,} sources. Only candidate MP3s are saved.", flush=True)
    started = time.monotonic()
    with tarfile.open(archive, "r|gz", bufsize=256*1024) as source:
        for member in source:
            if time.monotonic() > deadline:
                raise TimeoutError("Candidate preparation exceeded its time budget")
            name = member.name.removeprefix("./")
            if name == prefix + "validated.tsv":
                with source.extractfile(member) as stream:
                    raw = stream.read()
                if hashlib.sha256(raw).hexdigest() != cfg["tsv_sha256"]["validated.tsv"]:
                    raise ValueError("Validated metadata changed")
                records = candidate_rows(raw, chosen, sp)
                del raw
                continue
            if not name.startswith(prefix + "clips/"):
                continue
            key = name[len(prefix + "clips/"):]
            if key not in pending:
                continue
            if not member.isfile() or not 0 < member.size <= DATA["max_clip_bytes"]:
                raise ValueError("Unexpected audio member")
            pending.remove(key)
            with source.extractfile(member) as stream:
                raw = stream.read()
            if hashlib.sha256(raw).digest() != audio[key]:
                raise ValueError("MP3 content changed during preparation")
            try:
                samples, info = waveform(io.BytesIO(raw))
            except (sf.LibsndfileError, ValueError, OSError):
                samples, info = None, {"exclusion": "audio_decode_error"}
            if key in official:
                if samples is None:
                    failures[info["exclusion"]] += 1
                else:
                    known_pcm.add(info["waveform_sha256"])
            else:
                facts[key] = info
                if samples is not None:
                    with (out / "PRIVATE-clips" / key).open("xb") as file:
                        file.write(raw)
            done = total - len(pending)
            if done % 1000 == 0 or not pending:
                minutes = (time.monotonic()-started) * len(pending) / done / 60
                print(f"[{'#'*int(20*done/total):.<20}] {done}/{total} | audio ETA {minutes:.1f} min", flush=True)
                if shutil.disk_usage(out).free < cfg["reserve_bytes"]:
                    raise OSError("Keep at least 1 GiB free")
            if not pending and records is not None:
                break
    if pending or records is None:
        raise ValueError("Incomplete second archive scan")
    return records, facts, known_pcm, failures


def filter_rows(records, facts, known_pcm, audio, mini, cfg):
    kept, excluded, seen = [], Counter(), set()
    for row in sorted(records, key=lambda x: x["source_id"]):
        key = row["source_id"]
        reason = row["exclusion"]
        info = facts[key]
        row.update(info, original_sha256=audio[key].hex())
        reason = reason or info.get("exclusion")
        if not reason:
            pcm = info["waveform_sha256"]
            samples = math.ceil(info["decoded_frames"] * 16000 / info["source_rate"])
            frames = (samples + 80) // 160
            if info["duration_seconds"] > cfg["release"]["maximum_seconds"]:
                reason = "above_batch_limit"
            elif len(row["labels"]) > ((frames-7)//2+1)//2:
                reason = "frame_capacity"
            elif any(row.get(k) in mini[k] for k in KEYS):
                reason = "mini_overlap"
            elif pcm in known_pcm:
                reason = "official_waveform_duplicate"
            elif pcm in seen:
                reason = "candidate_waveform_duplicate"
            else:
                seen.add(pcm)
        if reason:
            excluded[reason] += 1
        else:
            kept.append(row)
    if len(kept) + sum(excluded.values()) != cfg["expected_clips"]:
        raise ValueError("Candidate accounting mismatch")
    return kept, excluded


def distribution(records):
    seconds = Counter()
    for row in records:
        seconds[row["speaker_hash"]] += row["duration_seconds"]
    total = sum(seconds.values())
    top = [value for _, value in seconds.most_common(5)]
    return dict(clips=len(records), speakers=len(seconds), decoded_hours=total/3600,
                top_speaker_share=top[0]/total if total else None,
                top_five_share=sum(top)/total if total else None,
                median_minutes_per_speaker=statistics.median(seconds.values())/60 if seconds else None,
                distinct_references=len({row["text_normalized"] for row in records}),
                label_tokens=sum(len(row["labels"]) for row in records),
                unknown_tokens=sum(row["unknown"] for row in records))


def prepare(out, archive_override, mini_override, cfg, assets):
    start = time.monotonic()
    archive = find_archive(archive_override, cfg["release"])
    used = sum(p.stat().st_size for p in Path("/kaggle/working").rglob("*") if p.is_file() and not p.is_symlink())
    if min(shutil.disk_usage(out).free, cfg["working_bytes"] - used) < 2 * 2**30:
        raise OSError("Use a session with 2 GiB free")
    for name, encoded in assets.items():
        (out / name).write_bytes(base64.b64decode(encoded))
    sp, _ = tokenizer(out, FA_PIN["sha256"], persian=True)
    mini, ledgers = mini_keys(mini_override, cfg["ledgers"])
    tables, hashes, repeats, audio, times = inventory(archive, cfg["release"])
    if hashes != cfg["tsv_sha256"] or any(repeats.values()):
        raise ValueError("Metadata differs from the original audit")
    official, chosen, before = select_paths(tables, times, audio, cfg)
    del tables, times
    (out / "PRIVATE-clips").mkdir()
    records, facts, known_pcm, failures = inspect_audio(
        archive, out, official, chosen, audio, sp, cfg, start + cfg["maximum_seconds"])
    kept, excluded = filter_rows(records, facts, known_pcm, audio, mini, cfg)
    path = out / "PRIVATE-candidates.jsonl"
    with path.open("x", encoding="utf-8") as file:
        for row in kept:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stats = distribution(kept)
    report = dict(attempt=out.name, config=cfg, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  python=sys.version, versions={k:version(k) for k in cfg["packages"]}, libsndfile=sf.__libsndfile_version__,
                  initial=before, retained=stats, exclusions=excluded, official_waveform_failures=failures,
                  official_waveforms_checked=len(official)-sum(failures.values()), verified_mini=ledgers,
                  manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  tokenizer=FA_PIN, status="candidates_only", test_scored=False, optimizer_updates=0,
                  elapsed_seconds=time.monotonic()-start,
                  limitations=["No independent check of speaker identity or re-encoded and trimmed recordings.",
                               "No manual verification of transcripts. All candidate prompts occur in train.",
                               "Mini checks cover only the verified ledgers listed above."])
    target = out / "validated-candidates.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Retained", stats, "Exclusions", dict(excluded), flush=True)
    print("Official waveform failures", dict(failures), flush=True)
    print("Share only", target, flush=True)
