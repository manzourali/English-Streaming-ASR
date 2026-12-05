"""Shared paths, atomic writes, and safe per-stage diagnostics."""
import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tokenizer_config.yaml"
DEFAULT_OUTPUT = Path("/kaggle/working/persian-surt-tokenizer")
CORPUS = Path("corpus/persian_cv27_normalized.txt")
MANIFEST = Path("corpus/corpus_manifest.json")
MODEL = Path("tokenizer/bpe.model")
TOKENS = Path("tokenizer/tokens.txt")
MODEL_CONFIG = Path("tokenizer/tokenizer_config.json")
PRIVATE = Path(".work")
TRANSCRIPTS = PRIVATE / "transcripts.jsonl"
RECEIPT = PRIVATE / "retrieval.json"
ALPHABET = "ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"
SPECIALS = {"<blk>": 0, "<sos/eos>": 1, "<unk>": 2}


class PipelineError(RuntimeError):
    """An actionable failure whose text is safe for the run log."""


def parse_args(description, argv):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv).out.resolve()


def config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_text(path, data):
    write_bytes(path, data.encode("utf-8"))


def write_json(path, data):
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def stage(out, name, operation):
    log_dir = out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.Logger(name)
    formatter = logging.Formatter("%(name)s | %(levelname)s | %(message)s")
    handlers = [logging.StreamHandler(sys.stdout),
                logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8")]
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    try:
        logger.info("Starting | output=%s", out)
        records = operation(logger)
        logger.info("Success | records=%s | output=%s", records, out)
    except PipelineError as exc:
        logger.error("Failed | output=%s | %s", out, exc)
        raise
    except Exception as exc:
        logger.error("Failed | output=%s | %s", out, type(exc).__name__)
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
