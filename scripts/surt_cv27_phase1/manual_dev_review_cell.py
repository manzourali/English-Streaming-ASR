"""Paste this complete file into a private Kaggle Python cell."""

OFFSET = 0
PAGE_SIZE = 50
RUN_DIR = ""       # Optional: complete epoch-04.mNX4Gx directory.
AUDIO_DIR = ""     # Optional: directory containing the original CV27 MP3s.
DEV_DIR = ""       # Optional: dev.eHGraT directory, for raw references and audio hashes.
ARCHIVE_FILE = ""  # Optional: mounted CV27 tar.gz, used only if cached audio is missing.

from pathlib import Path
from collections import Counter
from html import escape
import hashlib
import json
import tarfile
import tempfile

from IPython.display import Audio, HTML, display

PHASE_ROOT = Path("/kaggle/working/surt-cv27-phase1")
INPUT_ROOT = Path("/kaggle/input")
ATTEMPT = "epoch-04.mNX4Gx"
STEP = 109881
REVIEW_SHA = "3229007c30f3ae041f88c388d164af000be78576874c81ff00d890c4251d6a99"
DEV_MANIFEST_SHA = "6229c9d218d74ecff69a0c07ecd3f742620742f0f777eb4143fe59e964d6c680"
ARCHIVE_NAME = "common-voice-scripted-speech-27-0-persia-9d86e98b.tar.gz"
ARCHIVE_SHA = "f71fd362846433376b529d3f2ce4258a4075d9da8fe2b0f4b12465c12672a65d"
CLIP_PREFIX = "cv-corpus-27.0-2026-09-11/fa/clips"
ZWNJ = "\u200c"


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_jsonl(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def find_review():
    name = "expanded-review.json"
    local = PHASE_ROOT / "rnnt-expanded" / ATTEMPT / name
    if RUN_DIR:
        candidates = [Path(RUN_DIR) / name]
    else:
        candidates = [local]
        if not local.is_file():
            candidates += sorted(INPUT_ROOT.glob(f"**/{ATTEMPT}/{name}"))
    for path in candidates:
        if path.is_file() and file_sha(path) == REVIEW_SHA:
            return path
    raise FileNotFoundError(
        f"Attach the complete saved Expanded Epoch 4 output or set RUN_DIR to {ATTEMPT}."
    )


def find_dev_manifest():
    name = "PRIVATE-dev.jsonl"
    if DEV_DIR:
        candidates = [Path(DEV_DIR) / name]
    else:
        candidates = [PHASE_ROOT / "dev-reviews/dev.eHGraT" / name]
        if not candidates[0].is_file():
            candidates += sorted(INPUT_ROOT.glob(f"**/dev.eHGraT/{name}"))
    for path in candidates:
        if path.is_file() and file_sha(path) == DEV_MANIFEST_SHA:
            return {r["source_id"]: r for r in checked_jsonl(path, DEV_MANIFEST_SHA)}
    if DEV_DIR:
        raise ValueError("DEV_DIR does not contain the verified Notebook 32 manifest.")
    print("Original TSV references and audio hashes are optional. Showing saved normalized references.")
    return {}


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        current = [i]
        for j, hyp in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ref != hyp)))
        previous = current
    return previous[-1]


def metric(reference, hypothesis):
    return edit_distance(reference, hypothesis), len(reference)


def score(row):
    ref, hyp = row["reference"], row["hypothesis"]
    counts = {}
    counts["WER"] = metric(ref.split(), hyp.split())
    counts["CER"] = metric(list("".join(ref.split())), list("".join(hyp.split())))
    # Diagnostics only. These transformations do not alter the official scores.
    counts["WER (ZWNJ as space)"] = metric(ref.replace(ZWNJ, " ").split(), hyp.replace(ZWNJ, " ").split())
    counts["WER (ZWNJ removed)"] = metric(ref.replace(ZWNJ, "").split(), hyp.replace(ZWNJ, "").split())
    counts["CER (ZWNJ removed)"] = metric(
        list("".join(ref.replace(ZWNJ, "").split())),
        list("".join(hyp.replace(ZWNJ, "").split())),
    )
    return counts


def rate(counts):
    errors, reference = counts
    return errors / reference if reference else float("inf")


def cached_audio_roots(run):
    candidates = [Path(AUDIO_DIR)] if AUDIO_DIR else []
    if AUDIO_DIR and not candidates[0].is_dir():
        raise FileNotFoundError(candidates[0])
    receipt = run / "run.json"
    if receipt.is_file():
        root = json.loads(receipt.read_text(encoding="utf-8")).get("clip_root")
        if root:
            candidates.append(Path(root))
    candidates.extend([run / "PRIVATE-clips",
                       PHASE_ROOT / "rnnt-expanded/epoch-01.ssL9Bv/PRIVATE-clips",
                       PHASE_ROOT / "cache/clips"])
    extracted = globals().get("_manual_dev_audio_cache")
    if isinstance(extracted, Path):
        candidates.append(extracted)
    return list(dict.fromkeys(path for path in candidates if path.is_dir()))


def locate_audio(clip, roots, metadata):
    expected = metadata.get(clip, {}).get("original_sha256")
    for folder in roots:
        path = folder / clip
        if path.is_file() and (not expected or file_sha(path) == expected):
            return path
    return None


def extract_dev_audio(names, metadata):
    """Recover only the fixed Dev panel from the mounted, verified original archive."""
    if ARCHIVE_FILE:
        archive = Path(ARCHIVE_FILE)
    else:
        local = PHASE_ROOT / "cache" / ARCHIVE_NAME
        matches = [local] if local.is_file() else sorted(INPUT_ROOT.glob(f"**/{ARCHIVE_NAME}"))
        if not matches:
            raise FileNotFoundError("Audio cache is missing. Attach cv27-download or set AUDIO_DIR / ARCHIVE_FILE.")
        archive = matches[0]
    print("Checking mounted CV27 archive; this may take a few minutes.", flush=True)
    if archive.stat().st_size != 11236660956 or file_sha(archive) != ARCHIVE_SHA:
        raise ValueError("The mounted archive does not match the pinned Persian CV27 release.")
    cache = Path(tempfile.mkdtemp(prefix="surt-cv27-dev-listen-"))
    pending = set(names)
    written = 0
    print(f"Extracting {len(pending):,} Dev clips once for subsequent pages.", flush=True)
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            path = Path(member.name.removeprefix("./"))
            if path.parent.as_posix() != CLIP_PREFIX or path.name not in pending:
                continue
            if not member.isfile() or not 0 < member.size <= 8 * 1024**2:
                raise ValueError("Invalid CV27 audio member.")
            written += member.size
            if written > 512 * 1024**2:
                raise OSError("Dev audio exceeds the 512 MiB temporary extraction budget.")
            with stream.extractfile(member) as source:
                data = source.read()
            expected = metadata.get(path.name, {}).get("original_sha256")
            if expected and hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Audio hash mismatch: {path.name}")
            (cache / path.name).write_bytes(data)
            pending.remove(path.name)
            if len(pending) % 256 == 0:
                print(f"Audio cache: {len(names)-len(pending)}/{len(names)}", flush=True)
            if not pending:
                break
    if pending:
        raise FileNotFoundError(f"{len(pending)} Dev clips were missing from the archive.")
    globals()["_manual_dev_audio_cache"] = cache
    return cache


def persian_text(label, value):
    return (
        f'<div dir="ltr" style="font-size:12px;color:#627087;margin-top:8px">{escape(label)}</div>'
        f'<div dir="rtl" lang="fa" style="white-space:pre-wrap;text-align:right;'
        f'font-size:19px;line-height:1.9;overflow-wrap:anywhere;unicode-bidi:isolate">'
        f'{escape(value) if value else "(empty)"}</div>'
    )


def review_page():
    if type(OFFSET) is not int or OFFSET < 0 or type(PAGE_SIZE) is not int or PAGE_SIZE <= 0:
        raise ValueError("OFFSET must be a nonnegative integer and PAGE_SIZE must be positive.")
    review_path = find_review()
    report = json.loads(review_path.read_text(encoding="utf-8"))
    run = review_path.parent
    final = report["endpoints"]["final"]
    if report["attempt"] != ATTEMPT or report["test_scored"] or final["step"] != STEP:
        raise ValueError("Expected the saved Expanded Epoch 4 Dev evaluation.")
    predictions = checked_jsonl(run / f"PRIVATE-expanded-dev-{STEP:06d}.jsonl", final["predictions_sha256"])
    ids = {row["source_id"] for row in predictions}
    if len(ids) != len(predictions) or len(ids) != report["data"]["clips"]:
        raise ValueError("Unexpected Dev prediction count or duplicate clip IDs.")
    if any(Path(name).name != name or not name.endswith(".mp3") for name in ids):
        raise ValueError("Invalid CV27 clip filename.")
    metadata = find_dev_manifest()
    if metadata and (set(metadata) != ids or any(
            row["reference"] != metadata[row["source_id"]]["text_normalized"] for row in predictions)):
        raise ValueError("The saved reference manifest and predictions differ.")

    ranked = [(row, score(row)) for row in predictions]
    totals, denominators = Counter(), Counter()
    for _, scores in ranked:
        for name, (errors, reference) in scores.items():
            totals[name] += errors
            denominators[name] += reference
    official = final["results"]["expanded"]
    if (totals["WER"], denominators["WER"], totals["CER"], denominators["CER"]) != (
            official["word_errors"], official["reference_words"],
            official["character_errors"], official["reference_characters"]):
        raise ValueError("Recomputed scores do not reproduce the saved Dev report.")
    ranked.sort(key=lambda item: (-rate(item[1]["WER"]), -rate(item[1]["CER"]), item[0]["source_id"]))
    page = ranked[OFFSET:OFFSET + PAGE_SIZE]
    if not page:
        print(f"No rows at OFFSET={OFFSET}. Total clips: {len(ranked)}.")
        return

    print(f"Expanded Epoch 4 | step {STEP:,} | {len(ranked):,} Dev clips")
    print("Full-panel micro-averages (errors / reference units):")
    for name in totals:
        pair = (totals[name], denominators[name])
        print(f"  {name}: {rate(pair):.2%} ({pair[0]:,}/{pair[1]:,})")
    print("WER and CER reproduce the original scorer. ZWNJ variants are diagnostic only.")
    print(f"Showing ranks {OFFSET+1}–{OFFSET+len(page)} of {len(ranked)}, highest original WER first.")

    roots = cached_audio_roots(run)
    paths = {row["source_id"]: locate_audio(row["source_id"], roots, metadata) for row, _ in page}
    if any(path is None for path in paths.values()):
        roots += sorted(INPUT_ROOT.glob("**/epoch-01.ssL9Bv/PRIVATE-clips"))
        paths = {name: path or locate_audio(name, roots, metadata) for name, path in paths.items()}
    if any(path is None for path in paths.values()):
        cache = extract_dev_audio(ids, metadata)
        roots.insert(0, cache)
        paths = {name: locate_audio(name, roots, metadata) for name in paths}
    if not all(paths.values()):
        raise FileNotFoundError("Audio is still missing after cache discovery.")
    if not metadata:
        print("Audio matched by CV27 source filename. Mount dev.eHGraT to verify individual audio hashes.")

    for i, (row, scores) in enumerate(page, start=OFFSET + 1):
        clip = row["source_id"]
        ref, hyp = row["reference"], row["hypothesis"]
        w, c = scores["WER"], scores["CER"]
        spacing = " | ".join(f"{name}: {rate(value):.1%}" for name, value in scores.items()
                             if name not in ("WER", "CER"))
        raw = metadata.get(clip, {}).get("text_original")
        body = f'<section style="border-top:1px solid #8c99a8;padding:12px 4px">'
        body += f'<div dir="ltr"><b>#{i}</b> &nbsp; {escape(clip)}</div>'
        body += (f'<div dir="ltr" style="margin-top:6px"><b>WER {rate(w):.2%} ({w[0]}/{w[1]})'
                 f' &nbsp; | &nbsp; CER {rate(c):.2%} ({c[0]}/{c[1]})</b></div>')
        body += f'<div dir="ltr" style="font-size:12px;margin-top:4px">{escape(spacing)}</div>'
        if isinstance(raw, str) and raw != ref:
            body += persian_text("Original CV27 reference", raw)
        body += persian_text("Reference used for scoring", ref)
        body += persian_text("Model transcription", hyp)
        body += (f'<div dir="ltr" style="font-size:12px;margin-top:6px">'
                 f'ZWNJ count — reference: {ref.count(ZWNJ)}, model: {hyp.count(ZWNJ)}</div></section>')
        display(HTML(body))
        display(Audio(filename=str(paths[clip]), embed=True, autoplay=False))
    print(f"Next page: OFFSET = {OFFSET + len(page)}")


review_page()
