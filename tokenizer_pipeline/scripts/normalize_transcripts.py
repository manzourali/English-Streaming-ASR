"""Normalize Persian CV27 transcripts and write a reproducible UTF-8 corpus."""
import json
import platform
import unicodedata
from collections import Counter
from functools import lru_cache

from common import (
    CORPUS, MANIFEST, RECEIPT, SPECIALS, TRANSCRIPTS, PipelineError, config,
    parse_args, read_json, sha256, stage, write_json, write_text,
)

LETTERS = str.maketrans({"ي": "ی", "ك": "ک"})
ZWNJ = "\u200c"


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFC", text.translate(LETTERS)).split())


@lru_cache(maxsize=4096)
def script_bucket(character):
    category = unicodedata.category(character)
    if character == ZWNJ:
        return "zwnj"
    if character.isspace():
        return "whitespace"
    if category.startswith("L"):
        name = unicodedata.name(character, "")
        if name.startswith("ARABIC "):
            return "arabic_script_letters"
        if "LATIN" in name:
            return "latin_letters"
        return "other_letters"
    if category.startswith("N"):
        return "numbers"
    if category.startswith("P"):
        return "punctuation"
    if category.startswith("M"):
        return "combining_marks"
    return "other"


def normalize_rows(rows, *, keep_mixed_script):
    seen = set()
    counts = dict(original_records=0, nonempty_normalized_records=0,
                  changed_by_normalization=0, mixed_script_records=0,
                  non_persian_records=0, suspicious_format_records=0)
    filtered = Counter(dict(empty=0, non_persian=0, mixed_script=0, reserved_or_control=0, duplicate=0))
    for raw in rows:
        counts["original_records"] += 1
        if not isinstance(raw, str):
            raise PipelineError("Transcript checkpoint contains a non-string record.")
        text = normalize_text(raw)
        counts["changed_by_normalization"] += text != raw
        if not text:
            filtered["empty"] += 1
            continue
        counts["nonempty_normalized_records"] += 1
        scripts = {script_bucket(char) for char in text}
        has_persian_script = "arabic_script_letters" in scripts
        mixed = has_persian_script and bool(scripts & {"latin_letters", "other_letters"})
        suspicious = any(unicodedata.category(char).startswith("C") and char != ZWNJ for char in text)
        counts["suspicious_format_records"] += suspicious
        counts["non_persian_records"] += not has_persian_script
        counts["mixed_script_records"] += mixed
        if any(piece in text for piece in SPECIALS) or "▁" in text or any(
            unicodedata.category(char) in {"Cc", "Cs"} for char in text
        ):
            filtered["reserved_or_control"] += 1
        elif not has_persian_script:
            filtered["non_persian"] += 1
        elif mixed and not keep_mixed_script:
            filtered["mixed_script"] += 1
        elif text in seen:
            filtered["duplicate"] += 1
        else:
            seen.add(text)
    counts["normalized_unique_records"] = len(seen)
    counts["filtered_records_by_reason"] = dict(filtered)
    return sorted(seen), counts


def prepare_corpus(out, log):
    cfg = config()
    retrieval = read_json(out / RECEIPT)
    if (retrieval.get("status") != "success" or retrieval.get("dataset") != cfg["dataset"]
            or retrieval.get("transcripts_sha256") != sha256(out / TRANSCRIPTS)):
        raise PipelineError("Run download_metadata.py to create a verified transcript checkpoint.")
    with (out / TRANSCRIPTS).open(encoding="utf-8", errors="strict") as source:
        sentences, counts = normalize_rows((json.loads(line) for line in source), **cfg["normalization"])
    if counts["original_records"] != retrieval["records"] or not sentences:
        raise PipelineError("Transcript counts differ from the acquisition receipt or the corpus is empty.")
    text = "\n".join(sentences) + "\n"
    characters = Counter(text.replace("\n", ""))
    composition = Counter()
    unique_composition = Counter()
    for char, count in characters.items():
        bucket = script_bucket(char)
        composition[bucket] += count
        unique_composition[bucket] += 1
    write_text(out / CORPUS, text)
    manifest = {
        "dataset": cfg["dataset"], "retrieval": retrieval, "normalization": cfg["normalization"],
        "normalization_rules": "Arabic Yeh/Kaf translation, NFC, whitespace collapsed, sorted exact deduplication",
        "script_detection": "Unicode letter-name heuristic, not language identification",
        "encoding": "UTF-8", "python_version": platform.python_version(),
        "unicode_version": unicodedata.unidata_version, "counts": counts,
        "corpus_bytes": (out / CORPUS).stat().st_size, "corpus_sha256": sha256(out / CORPUS),
        "characters_including_line_endings": len(text), "unique_characters_excluding_line_endings": len(characters),
        "character_composition": dict(composition), "unique_character_composition": dict(unique_composition),
        "character_counts_by_codepoint": {f"U+{ord(c):04X}": n for c, n in characters.items()},
        "corpus_distribution": "Private working file. Excluded from the portable ZIP per dataset terms.",
    }
    write_json(out / MANIFEST, manifest)
    log.info("Source=%s | deduplicated=%s | filtered=%s | mixed-script detected=%s",
             counts["original_records"], len(sentences), counts["filtered_records_by_reason"],
             counts["mixed_script_records"])
    return len(sentences)


def main(argv=None):
    out = parse_args(__doc__, argv)
    return stage(out, "normalize_transcripts", lambda log: prepare_corpus(out, log))


if __name__ == "__main__":
    main()
