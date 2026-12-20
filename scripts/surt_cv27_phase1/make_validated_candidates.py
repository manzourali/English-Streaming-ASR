"""Generate one self-contained CPU Kaggle cell from pinned project sources."""
import ast
import base64
import hashlib
import json
from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / "configs/surt_cv27_phase1"
SETTINGS = '''ARCHIVE_FILE = ""  # Leave empty to discover the mounted Persian CV27 .tar.gz.
MINI_ROOT = ""     # Optional path to the three pinned mini ledgers.
'''

LAUNCH = '''
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile


def run_candidates():
    base = Path("/kaggle/working/surt-cv27-phase1/validated-candidates")
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="new-speakers.", dir=base))
    print("Private output", out, flush=True)
    source = SOURCE.encode("utf-8")
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError("Embedded source changed. Paste the complete cell again.")
    script = out / "validated_candidates.py"
    script.write_bytes(source)
    with (out / "prepare.log").open("x", encoding="utf-8") as log:
        def run(argv):
            with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace", umask=0o077) as proc:
                try:
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    if proc.wait():
                        raise subprocess.CalledProcessError(proc.returncode, argv)
                except BaseException:
                    if proc.poll() is None:
                        proc.terminate()
                    raise

        with tempfile.TemporaryDirectory(prefix="cv27-cpu-") as tmp:
            python = Path("/tmp/surt-cv27-venv/bin/python")
            if not python.is_file():
                print("Preparing the isolated CPU audio and tokenizer environment", flush=True)
                root = Path(tmp)
                run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--target", str(root / "tools"),
                     "--disable-pip-version-check", "uv==0.8.22"])
                uv = str(root / "tools/bin/uv")
                run([uv, "venv", "--python", "3.12.10", str(root / "env")])
                python = root / "env/bin/python"
                run([uv, "pip", "install", "--python", str(python), "--only-binary", ":all:",
                     *[f"{name}=={v}" for name, v in PACKAGES.items()]])
            run([str(python), "-I", "-B", "-u", str(script), ARCHIVE_FILE, MINI_ROOT])
    return out


CANDIDATE_DIR = run_candidates()
'''


def functions(filename, names):
    text = (HERE / filename).read_text(encoding="utf-8")
    found = {node.name: ast.get_source_segment(text, node) for node in ast.parse(text).body
             if isinstance(node, ast.FunctionDef) and node.name in names}
    return "\n\n".join(found[name] for name in names)


def build():
    cfg = json.loads((CONFIG / "validated_candidates.json").read_bytes())
    phase = json.loads((CONFIG / "phase1.json").read_bytes())
    token = ROOT / "tokenizer_pipeline"
    release = yaml.safe_load((token / "configs/tokenizer_config.yaml").read_text())["dataset"]
    cfg["release"] = dict(release, dev_sha256=cfg["tsv_sha256"]["dev.tsv"], minimum_seconds=phase["data"]["min_clip_seconds"],
                          maximum_seconds=json.loads((CONFIG / "rnnt_epoch8.json").read_bytes())["max_batch_seconds"])
    ledgers = json.loads((CONFIG.parent / "surt_pilot/exposure-inventory-v1.json").read_bytes())
    cfg["ledgers"] = {Path(row["path"]).name: row["sha256"] for row in ledgers["files"]}
    packages = dict(row.split("==") for row in (CONFIG.parent / "surt_base/requirements-kaggle.txt").read_text().splitlines()
                    if row and not row.startswith("#"))
    cfg["packages"] = {k: packages[k] for k in ("numpy", "scipy", "soundfile", "sentencepiece", "protobuf", "cffi", "pycparser")}
    fa = json.loads((CONFIG.parent / "surt_tokenizer_swap/phase2.json").read_bytes())["persian_tokenizer"]
    assets = {}
    for name, digest in fa["sha256"].items():
        body = (ROOT / "assets/lang_bpe_500_fa" / name).read_bytes()
        if hashlib.sha256(body).hexdigest() != digest:
            raise ValueError("Tokenizer asset differs from the original Persian pin")
        assets[name] = base64.b64encode(body).decode("ascii")

    inventory = (HERE / "validated_audit.py").read_text().split("def fill_missing_durations", 1)[0]
    normalizer = (token / "scripts/normalize_transcripts.py").read_text(encoding="utf-8")
    source = "\n\n".join([
        inventory, "from functools import lru_cache\nPipelineError = ValueError",
        f"DATA = {phase['data']!r}\nDATASET = {release!r}\nFA_PIN = {fa!r}\nSPECIALS = FA_PIN['special_ids']",
        "KEYS = ('speaker_hash', 'source_id', 'source_id_sha256', 'original_sha256', 'waveform_sha256')",
        normalizer[normalizer.index("LETTERS ="):normalizer.index("def prepare_corpus")],
        functions("validated_audit.py", ["summarize"]),
        functions("corpus.py", ["digest", "selections", "waveform", "walk_records"]),
        functions("recognition.py", ["tokenizer"]),
        (HERE / "validated_candidates.py").read_text(encoding="utf-8"),
        f"CONFIG = {cfg!r}\nASSETS = {assets!r}",
        """if sys.version_info[:3] != (3, 12, 10) or any(version(k) != v for k, v in CONFIG['packages'].items()):
    raise RuntimeError("CPU environment drift. Use a fresh private CPU session with Internet enabled.")
prepare(Path(__file__).parent, sys.argv[1], sys.argv[2], CONFIG, ASSETS)
""",
    ]).encode()
    return source, cfg["packages"]


if __name__ == "__main__":
    source, packages = build()
    delimiter = "'" * 3
    if delimiter in source.decode():
        raise ValueError("Unexpected embedded delimiter")
    header = f"PACKAGES = {packages!r}\nDIGEST = '{hashlib.sha256(source).hexdigest()}'\n"
    body = "SOURCE = r" + delimiter + source.decode() + delimiter + "\n"
    path = ROOT / "outputs/33c_cv27_validated_candidates_cell.txt"
    path.parent.mkdir(exist_ok=True)
    path.write_text(SETTINGS + header + body + LAUNCH, encoding="utf-8")
