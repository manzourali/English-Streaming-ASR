"""Shared paths, receipts and immutable artifacts for the CV27 experiment."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, writer):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    with temporary.open("xb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    # A resumed cell cannot replace a receipt or checkpoint from another attempt.
    os.link(temporary, path)
    temporary.unlink()


def write(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic(path, lambda stream: stream.write(data.encode("utf-8")))


def write_rows(path, rows):
    def save(stream):
        for row in rows:
            stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
    atomic(path, save)


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def verify(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"Missing or mismatched SHA-256: {path}")
    return path


def head(repo):
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


CONFIG_PATH = ROOT / "configs/surt_cv27_phase1/phase1.json"
BASE_PATH = ROOT / "configs/surt_base/pins.json"
TOKEN_PATH = ROOT / "configs/surt_tokenizer_swap/phase2.json"
BUILD_PATH = ROOT / "tokenizer_pipeline/configs/tokenizer_config.yaml"
FA = ROOT / "assets/lang_bpe_500_fa"
EN = ROOT / "assets/surt_lang_bpe_500"
CFG = read(CONFIG_PATH)
BASE = read(BASE_PATH)
FA_PIN = read(TOKEN_PATH)["persian_tokenizer"]

sys.path.insert(0, str(ROOT / "tokenizer_pipeline/scripts"))
# The tokenizer scripts import their own top-level 'common'. Expose this phase's
# module under a distinct filename so both entry points retain their imports.
from normalize_transcripts import normalize_text, normalize_rows  # noqa: E402
sys.path.pop(0)
