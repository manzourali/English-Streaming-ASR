"""Private, read-only inventory of validated Persian CV27 recordings outside official splits."""
from collections import Counter
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import sys
import tarfile
import tempfile
import time
import unicodedata


SPLITS = ("train", "dev", "test")
WORK = Path("/kaggle/working/surt-cv27-phase1")


def find_archive(override, pin):
    if override:
        path = Path(override)
    else:
        mounted = Path("/kaggle/input/notebooks/alimanzour77/cv27-download/cv27-dataset") / pin["filename"]
        paths = [mounted] if mounted.is_file() else list(Path("/kaggle/input").rglob(pin["filename"]))
        if len(paths) != 1:
            raise FileNotFoundError(f"Found {len(paths)} matching CV27 archives. Attach cv27-download or set ARCHIVE_FILE.")
        path = paths[0]
    if not path.is_file() or path.stat().st_size != pin["archive_bytes"]:
        raise ValueError("Check ARCHIVE_FILE. Expected the full pinned CV27 Persian archive.")
    return path


class ArchiveReader:
    """Hash compressed bytes during the sequential scan, including trailing bytes."""

    def __init__(self, stream, total):
        self.stream = stream
        self.total = total
        self.digest = hashlib.sha256()
        self.start = time.monotonic()
        self.progress = 0

    def read(self, size):
        block = self.stream.read(size)
        self.digest.update(block)
        done = self.stream.tell()
        percent = int(100 * done / self.total)
        if percent >= self.progress + 5:
            self.progress = percent
            minutes = (time.monotonic() - self.start) * (self.total - done) / done / 60
            print(f"[{'#'*(percent//5):.<20}] {percent}% | archive scan | ETA {minutes:.1f} min", flush=True)
        return block


def clip_name(value):
    name = value.strip().removeprefix("./").removeprefix("clips/")
    if not name.endswith(".mp3") or "/" in name or "\\" in name:
        raise ValueError("Unexpected MP3 path in metadata")
    return name


def table(raw, name, columns):
    csv.field_size_limit(16 * 1024**2)
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE, strict=True)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or not set(columns) <= set(headers):
            raise ValueError(f"Unexpected columns in {name}")
        for row in reader:
            if None in row or any(row[k] is None for k in columns):
                raise ValueError(f"Malformed row in {name} at line {reader.line_num}")
            yield row


def clip_table(raw, name):
    records = {}
    duplicates = 0
    for row in table(raw, name, ("path", "client_id", "sentence", "locale")):
        if row["locale"] != "fa":
            raise ValueError(f"Wrong locale in {name}")
        key = clip_name(row["path"])
        speaker = sys.intern(row["client_id"].strip())
        text = normalize_text(row["sentence"])
        item = (speaker, hashlib.sha256(text.encode()).digest() if text else None)
        if key in records:
            if records[key] != item:
                raise ValueError(f"Conflicting rows for one path in {name}")
            duplicates += 1
        records[key] = item
    return records, duplicates


def durations(raw):
    result = {}
    for row in table(raw, "clip_durations.tsv", ("clip", "duration[ms]")):
        key = clip_name(row["clip"])
        try:
            milliseconds = float(row["duration[ms]"])
        except ValueError:
            continue
        if not math.isfinite(milliseconds) or milliseconds <= 0:
            continue
        if key in result and result[key] != milliseconds:
            raise ValueError("Conflicting clip durations")
        result[key] = milliseconds
    return result


def inventory(path, pin):
    prefix = pin["release"] + "/" + pin["locale"] + "/"
    names = {name + ".tsv" for name in (*SPLITS, "validated", "clip_durations")}
    records, hashes, repeats, audio, times = {}, {}, {}, {}, {}
    with path.open("rb") as stream:
        reader = ArchiveReader(stream, pin["archive_bytes"])
        options = {"stream": True} if sys.version_info >= (3, 13) else {}
        with tarfile.open(fileobj=reader, mode="r|gz", bufsize=256*1024, **options) as archive:
            for member in archive:
                location = member.name.removeprefix("./")
                if not location.startswith(prefix):
                    continue
                name = location[len(prefix):]
                if name in names:
                    if not member.isfile() or name in hashes or member.size > 512 * 1024**2:
                        raise ValueError(f"Unexpected archive member: {name}")
                    with archive.extractfile(member) as file:
                        raw = file.read()
                    hashes[name] = hashlib.sha256(raw).hexdigest()
                    if name == "clip_durations.tsv":
                        times = durations(raw)
                        count = len(times)
                    else:
                        split = name[:-4]
                        records[split], repeats[split] = clip_table(raw, name)
                        count = len(records[split])
                    print(f"Read {name} | {count:,} distinct paths", flush=True)
                    del raw
                elif name.startswith("clips/") and name.endswith(".mp3"):
                    key = clip_name(name)
                    if not member.isfile() or key in audio or member.size > 64 * 1024**2:
                        raise ValueError("Unexpected or duplicate MP3 member")
                    with archive.extractfile(member) as file:
                        audio[key] = hashlib.sha256(file.read()).digest() if member.size else None
        while reader.read(1024**2):
            pass
    if reader.digest.hexdigest() != pin["archive_sha256"]:
        raise ValueError("Archive SHA-256 differs from the verified CV27 release")
    if set(records) != {*SPLITS, "validated"} or not audio:
        raise ValueError("Missing official TSV or audio members")
    if (hashes["train.tsv"] != pin["member_sha256"] or len(records["train"]) != pin["expected_records"]
            or hashes["dev.tsv"] != pin["dev_sha256"] or repeats["train"]):
        raise ValueError("The training or development metadata differs from the project pins")
    print(f"Verified CV27 SHA-256 | {len(audio):,} MP3 members", flush=True)
    return records, hashes, repeats, audio, times


def fill_missing_durations(path, pin, missing, times):
    # Only use a second scan if the release lacks duration metadata for relevant clips.
    if not missing:
        return 0
    import soundfile as sf
    print(f"Reading MP3 headers for {len(missing):,} missing durations", flush=True)
    prefix = pin["release"] + "/" + pin["locale"] + "/clips/"
    filled = 0
    with tarfile.open(path, "r|gz", bufsize=256*1024) as archive:
        for member in archive:
            location = member.name.removeprefix("./")
            if not location.startswith(prefix) or location[len(prefix):] not in missing:
                continue
            key = location[len(prefix):]
            missing.remove(key)
            with archive.extractfile(member) as file:
                try:
                    info = sf.info(io.BytesIO(file.read()))
                except (RuntimeError, ValueError):
                    continue
            if info.samplerate > 0 and 0 < info.frames < info.samplerate * 3600:
                times[key] = info.frames * 1000 / info.samplerate
                filled += 1
            if not missing:
                break
    return filled


def summarize(records, keys, times):
    speakers = set()
    total = known = missing_ids = 0
    for key in keys:
        speaker = records[key][0]
        if speaker:
            speakers.add(speaker)
        else:
            missing_ids += 1
        if key in times:
            total += times[key]
            known += 1
    hours = round(total / 3600000, 5)
    return dict(clips=len(keys), speakers=len(speakers), hours=hours if known == len(keys) else None,
                known_hours=hours, missing_duration=len(keys)-known, missing_client_id=missing_ids)


def analyze(tables, audio, times, pin):
    validated = tables["validated"]
    speakers = {split: {s for s, _ in data.values() if s} for split, data in tables.items()}
    official = set().union(*(tables[k] for k in SPLITS))
    held = speakers["dev"] | speakers["test"]
    known = held | speakers["train"]
    official_audio = {audio[k] for k in official if audio.get(k)}
    held_text = {text for split in ("dev", "test") for _, text in tables[split].values() if text}
    train_text = {text for _, text in tables["train"].values() if text}
    overlap, totals = {}, {}
    for split, data in tables.items():
        totals[split] = summarize(data, data, times)
        totals[split]["missing_or_empty_audio"] = sum(not audio.get(k) for k in data)
        if split != "validated":
            common = data.keys() & validated.keys()
            overlap[split] = dict(in_validated=len(common), absent_from_validated=len(data)-len(common),
                                  different_client_id=sum(data[k][0] != validated[k][0] for k in common),
                                  different_normalized_reference=sum(data[k][1] != validated[k][1] for k in common))
    pairs = {}
    for first, second in itertools.combinations(SPLITS, 2):
        pairs[first + "_" + second] = dict(paths=len(tables[first].keys() & tables[second].keys()),
                                           speakers=len(speakers[first] & speakers[second]))
    if any(totals[k]["missing_or_empty_audio"] or totals[k]["missing_client_id"]
           or overlap[k]["different_client_id"] for k in SPLITS):
        raise ValueError("Incomplete official audio or speaker identity. Cannot certify the overlap counts.")

    extras = validated.keys() - official
    rejected = Counter()
    accepted = {"new_speakers": [], "existing_train_speakers": []}
    seen = set()
    # Reject every ambiguous duplicate group with multiple claimed speakers.
    owners, ambiguous = {}, set()
    for key in extras:
        digest = audio.get(key)
        speaker = validated[key][0]
        if digest and owners.setdefault(digest, speaker) != speaker:
            ambiguous.add(digest)
    for key in sorted(extras):
        speaker, text = validated[key]
        digest = audio.get(key)
        if not speaker:
            rejected["missing_speaker"] += 1
        elif speaker in held:
            rejected["dev_or_test_speaker"] += 1
        elif not digest:
            rejected["missing_or_empty_audio"] += 1
        elif digest in official_audio:
            rejected["same_mp3_as_official"] += 1
        elif digest in ambiguous:
            rejected["ambiguous_mp3_speaker"] += 1
        elif not text:
            rejected["empty_reference"] += 1
        elif key not in times:
            rejected["unknown_duration"] += 1
        elif not pin["minimum_seconds"] <= times[key]/1000 <= pin["maximum_seconds"]:
            rejected["outside_duration_window"] += 1
        elif digest in seen:
            rejected["duplicate_mp3_within_pool"] += 1
        else:
            seen.add(digest)
            group = "existing_train_speakers" if speaker in speakers["train"] else "new_speakers"
            accepted[group].append(key)
    new = accepted["new_speakers"]
    combined = new + accepted["existing_train_speakers"]
    if len(combined) + sum(rejected.values()) != len(extras) or any(validated[k][0] in known for k in new):
        raise ValueError("Candidate accounting mismatch")
    pools = dict(outside_official_paths=extras,
                 outside_official_paths_and_speakers=[k for k in extras if validated[k][0] and validated[k][0] not in known],
                 **accepted, combined=combined,
                 new_speakers_excluding_dev_test_text=[k for k in new if validated[k][1] not in held_text],
                 new_speakers_excluding_all_split_text=[k for k in new if validated[k][1] not in held_text
                                                        and validated[k][1] not in train_text])
    stats = {name: summarize(validated, keys, times) for name, keys in pools.items()}
    return dict(tables=totals, membership=overlap, official_overlap=pairs, official_union_clips=len(official),
                outside_path_exclusions=dict(rejected), pools=stats,
                new_speaker_distinct_normalized_references=len({validated[k][1] for k in new}))


def main(override, pin, source_hash):
    start = time.monotonic()
    path = find_archive(override, pin)
    base = WORK / "validated-audits"
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="inventory.", dir=base))
    print("Private attempt", out, flush=True)
    tables, hashes, repeats, audio, times = inventory(path, pin)
    wanted = set().union(*(data.keys() for data in tables.values()))
    missing = {key for key in wanted if audio.get(key) and key not in times}
    filled = fill_missing_durations(path, pin, missing, times)
    result = analyze(tables, audio, times, pin)
    report = dict(attempt=out.name, release=pin, python=sys.version, source_sha256=source_hash,
                  tsv_sha256=hashes, repeated_identical_rows=repeats, mp3_members=len(audio),
                  duration_source="clip_durations.tsv milliseconds, MP3 headers for missing entries",
                  header_fallback_clips=filled, optimizer_updates=0, test_scored=False,
                  elapsed_seconds=time.monotonic()-start, **result,
                  limitations=["Speaker identity uses exact nonempty client_id within CV27.",
                               "MP3 SHA-256 cannot exclude re-encodings, trims or near duplicates.",
                               "Hours use metadata, not decoded waveforms. No audio quality or BPE acceptance check.",
                               "Previous releases and mini exposure ledgers are outside this inventory."])
    target = out / "validated-audit.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Official train membership in validated", result["membership"]["train"])
    for label, item in {**result["tables"], **result["pools"]}.items():
        hours = f"{item['hours']:.2f}" if item["hours"] is not None else "incomplete"
        print(f"{label:42s} | {item['clips']:7,d} clips | {item['speakers']:5,d} speakers | {hours} hours")
    print("Share only", target, flush=True)


def build_cell():
    """Package the pinned release and project normalizer without Kaggle dependencies."""
    import ast
    import yaml

    here = Path(__file__).resolve()
    root = here.parents[2]
    tokenizer = root / "tokenizer_pipeline"
    configs = root / "configs/surt_cv27_phase1"
    dataset = yaml.safe_load((tokenizer / "configs/tokenizer_config.yaml").read_text())["dataset"]
    data = json.loads((configs / "phase1.json").read_bytes())["data"]
    review = json.loads((configs / "dev_review.json").read_bytes())
    epoch = json.loads((configs / "rnnt_epoch8.json").read_bytes())
    if dataset["archive_sha256"] != review["archive_sha256"] or dataset["expected_records"] != epoch["train_clips"]:
        raise ValueError("Inconsistent CV27 pins")
    pin = dict(dataset, dev_sha256=review["dev_tsv_sha256"], minimum_seconds=data["min_clip_seconds"],
               maximum_seconds=min(data["max_clip_seconds"], epoch["max_batch_seconds"]))
    normalization = (tokenizer / "scripts/normalize_transcripts.py").read_text(encoding="utf-8")
    function = next(node for node in ast.parse(normalization).body
                    if isinstance(node, ast.FunctionDef) and node.name == "normalize_text")
    snippet = normalization[normalization.index("LETTERS ="):].split("@lru_cache", 1)[0]
    if ast.get_source_segment(normalization, function) not in snippet:
        raise ValueError("Check tokenizer normalizer before embedding")
    source = here.read_text(encoding="utf-8").split("\ndef build_cell():", 1)[0] + snippet
    digest = hashlib.sha256(source.encode()).hexdigest()
    header = 'ARCHIVE_FILE = ""  # Optional absolute path to the mounted Persian CV27 .tar.gz.\n\n'
    dest = root / "outputs/33b_cv27_validated_audit_cell.txt"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(header + source + f"\nmain(ARCHIVE_FILE, {pin!r}, {digest!r})\n", encoding="utf-8")


if __name__ == "__main__":
    build_cell()
