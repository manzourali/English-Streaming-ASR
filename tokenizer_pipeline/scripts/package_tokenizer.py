"""Create and verify the portable tokenizer ZIP after independent validation."""
import hashlib
import os
import tempfile
import zipfile
from pathlib import Path

import sentencepiece as spm

from common import (
    MANIFEST, MODEL, MODEL_CONFIG, ROOT, TOKENS, PipelineError, parse_args,
    read_json, sha256, stage, write_text,
)
from normalize_transcripts import normalize_text
from validate_tokenizer import EXAMPLES, validate

REPORTS = (
    "tokenizer_report.json", "tokenizer_report.md", "vocabulary_analysis.json",
    "character_coverage.json", "encode_decode_validation.json", "icefall_compatibility_report.json",
)
SCRIPTS = (
    "common.py", "download_metadata.py", "normalize_transcripts.py", "train_tokenizer.py",
    "validate_tokenizer.py", "package_tokenizer.py", "run_pipeline.py",
)
SOURCES = ("README.md", "requirements.txt", "configs/tokenizer_config.yaml",
           *(f"scripts/{name}" for name in SCRIPTS))
ARTIFACTS = (MODEL, TOKENS, MODEL_CONFIG, MANIFEST, *(Path("reports") / name for name in REPORTS))
LOGS = ("download_metadata", "normalize_transcripts", "train_tokenizer", "validate_tokenizer")
ARCHIVE_NAME = "persian-surt-tokenizer"
SUMS = "SHA256SUMS.txt"


def package(out, log):
    destination = out.parent / f"{ARCHIVE_NAME}.zip"
    if destination.exists():
        raise PipelineError("Archive already exists for this attempt; preserved. Use a new attempt to rebuild.")
    validate(out, log)
    for name in SOURCES:
        source, target = ROOT / name, out / name
        if source.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
    files = sorted({str(path) for path in ARTIFACTS} | set(SOURCES) |
                   {f"logs/{name}.log" for name in LOGS if (out / f"logs/{name}.log").is_file()})
    for name in files:
        if not (out / name).is_file():
            raise PipelineError(f"Required bundle file is missing: {name}")
    checksums = {name: sha256(out / name) for name in files}
    sums = "".join(f"{digest}  {name}\n" for name, digest in checksums.items())
    write_text(out / SUMS, sums)

    with tempfile.TemporaryDirectory(dir=out.parent) as temp_dir:
        temp = Path(temp_dir)
        candidate = temp / destination.name
        with zipfile.ZipFile(candidate, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in [*files, SUMS]:
                archive.write(out / name, f"{ARCHIVE_NAME}/{name}")
        with zipfile.ZipFile(candidate) as archive:
            expected_members = {f"{ARCHIVE_NAME}/{name}" for name in [*files, SUMS]}
            if set(archive.namelist()) != expected_members or archive.testzip() is not None:
                raise PipelineError("ZIP inventory or CRC verification failed.")
            if archive.read(f"{ARCHIVE_NAME}/{SUMS}").decode("utf-8") != sums:
                raise PipelineError("ZIP checksum manifest differs from the original.")
            for name, digest in checksums.items():
                with archive.open(f"{ARCHIVE_NAME}/{name}") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        raise PipelineError(f"ZIP checksum mismatch for {name}.")
            archive.extract(f"{ARCHIVE_NAME}/{MODEL}", temp)
        original = spm.SentencePieceProcessor(model_file=str(out / MODEL))
        extracted = spm.SentencePieceProcessor(model_file=str(temp / ARCHIVE_NAME / MODEL))
        probes = [normalize_text(text) for text in EXAMPLES.values()]
        if original.encode(probes, out_type=int) != extracted.encode(probes, out_type=int):
            raise PipelineError("Extracted SentencePiece model emitted different token IDs.")
        os.replace(candidate, destination)
    log.info("ZIP verified | path=%s | bytes=%s | sha256=%s",
             destination, destination.stat().st_size, sha256(destination))
    return read_json(out / MANIFEST)["counts"]["normalized_unique_records"]


def main(argv=None):
    out = parse_args(__doc__, argv)
    return stage(out, "package_tokenizer", lambda log: package(out, log))


if __name__ == "__main__":
    main()
