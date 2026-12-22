"""Synchronize the standalone Kaggle preparation notebooks with the source files."""

import hashlib
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "prepare_data.py": ROOT / "scripts/surt_cft/prepare_data.py",
    "cft_audio.py": ROOT / "src/streaming_asr/datasets/cft_audio.py",
    "dataset_preparation.json": ROOT / "configs/surt_cft/dataset_preparation.json",
    "requirements-data.txt": ROOT / "configs/surt_cft/requirements-data.txt",
}
NOTEBOOKS = {
    "neyshekar": (37, "Persian noisy speech — Neyshekar v6 and MUSAN",
                  "All official Neyshekar splits plus the noise-only MUSAN subset. The output stores 16 kHz base speech, a split-disjoint noise bank, deterministic noise recipes and rendered noise previews. The shared reader renders noisy speech on demand without storing duplicate waveforms. Attach the part containing MUSAN to later notebooks that need synthetic noise."),
    "librispeech": (38, "English clean speech — LibriSpeech replay",
                    "The complete train-clean-100 and train-clean-360 sets and official clean dev/test. Attach the Neyshekar/MUSAN output before building the catalogue if you also want deterministic noisy LibriSpeech replay recipes. Clean and noisy views share a base recording."),
    "gigaspeech": (39, "English noisy speech — GigaSpeech candidates",
                    "The S training subset (XS or M can be selected before the first plan), fixed official dev/test and podcast/YouTube candidates. Source and transcript checks do not prove natural noise or one speaker; use the optional listening review and keep these records as candidates until the global audit. GigaSpeech requires approved access and a Hugging Face read token."),
}


def cell(kind, source, index):
    result = {"cell_type": kind, "id": f"cft-{index:02d}", "metadata": {},
              "source": textwrap.dedent(source).strip().splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def embedded_source():
    # Use adjacent string literals so the generated cell is readable and the files
    # are reproduced byte for byte, without a Git checkout or external loader.
    lines = ["# Generated from the project source. No edits are needed here.", "SOURCES = {"]
    for name, path in SOURCES.items():
        lines.append(f"    {name!r}: (")
        lines.extend(f"        {line!r}" for line in path.read_text(encoding="utf-8").splitlines(keepends=True))
        lines.append("    ),")
    lines.append("}")
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in SOURCES.items()}
    lines.append(f"SOURCE_HASHES = {hashes!r}")
    return "\n".join(lines) + "\n"


SETUP = '''
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid

ROOT = Path("/kaggle/working/cft-data") / (GROUP + "-" + GIGASPEECH_SUBSET if GROUP == "gigaspeech" else GROUP)
ROOT.mkdir(parents=True, exist_ok=True)
LOGS = ROOT / "logs"
LOGS.mkdir(exist_ok=True)
CACHE = Path("/tmp/cft-dataset-cache") / ROOT.name
RUNTIME = Path("/tmp/cft-dataset-runtime") / ROOT.name
VENV = RUNTIME / "venv"
PYTHON = VENV / "bin/python"
SOURCE_DIR = ROOT / "source"
SOURCE_DIR.mkdir(exist_ok=True)
ATTEMPT = uuid.uuid4().hex[:12]


def run_logged(command, label, env=None):
    path = LOGS / f"{label}.{ATTEMPT}.{uuid.uuid4().hex[:8]}.log"
    print(f"Live log: {path}", flush=True)
    with path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1,
                                   env=env)
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            status = process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
    print(f"Exit {status} | {path}", flush=True)
    if status:
        raise RuntimeError(f"{label} failed. Read the log above; completed shards are preserved.")


ENV = os.environ.copy()
ENV.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PIP_NO_CACHE_DIR="1", HF_HUB_DISABLE_XET="1",
           HF_HUB_VERBOSITY="error",
           HF_HUB_DOWNLOAD_TIMEOUT="120", HF_HUB_ETAG_TIMEOUT="30", TQDM_MININTERVAL="3")
# Prevent an unrelated inherited token from being sent to a public dataset.
ENV.pop("HF_TOKEN", None)
ENV["HF_HOME"] = str(RUNTIME / "hf-home")
RUNTIME.mkdir(parents=True, exist_ok=True)
if sys.version_info < (3, 11):
    raise RuntimeError("Use a Kaggle Python 3.11–3.13 CPU session")

for name, content in SOURCES.items():
    data = content.encode("utf-8")
    if hashlib.sha256(data).hexdigest() != SOURCE_HASHES[name]:
        raise RuntimeError(f"Embedded source digest mismatch: {name}")
    path = SOURCE_DIR / name
    if path.exists() and path.read_bytes() != data:
        raise RuntimeError(f"Output has a different source version: {name}. Use a fresh output directory.")
    if not path.exists():
        path.write_bytes(data)

if not PYTHON.is_file():
    run_logged([sys.executable, "-m", "venv", str(VENV)], "venv", ENV)
pins = dict(line.split("==") for line in SOURCES["requirements-data.txt"].splitlines()
            if line and not line.startswith("#"))
version_code = "import importlib.metadata as m, json, sys; print(json.dumps({n: m.version(n) for n in sys.argv[1:]}))"
check = subprocess.run([str(PYTHON), "-c", version_code, *pins], capture_output=True, text=True, env=ENV)
if check.returncode != 0 or json.loads(check.stdout) != pins:
    run_logged([str(PYTHON), "-m", "pip", "install", "--no-cache-dir", "-r",
                str(SOURCE_DIR / "requirements-data.txt")], "install", ENV)
run_logged([str(PYTHON), "-m", "pip", "check"], "pip-check", ENV)
actual = json.loads(subprocess.check_output([str(PYTHON), "-c", version_code, *pins], text=True, env=ENV))
if actual != pins:
    raise RuntimeError("Preparation environment does not match the direct dependency pins")
freeze = subprocess.check_output([str(PYTHON), "-m", "pip", "freeze"], text=True, env=ENV)
(LOGS / f"environment.{ATTEMPT}.txt").write_text(freeze, encoding="utf-8")
print("Prepared CPU environment. Working storage free:", round(shutil.disk_usage(ROOT).free / 1024**3, 2), "GiB")
'''

RUNNER = '''
def execute(action):
    env = ENV.copy()
    if GROUP == "gigaspeech" and action in ("plan", "prepare"):
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN").strip()
        if not token or not token.isascii() or any(char.isspace() for char in token):
            raise ValueError("HF_TOKEN must contain the approved Hugging Face token only")
        env["HF_TOKEN"] = token
    command = [str(PYTHON), "-u", str(SOURCE_DIR / "prepare_data.py"),
               "--action", action, "--group", GROUP, "--subset", GIGASPEECH_SUBSET,
               "--config", str(SOURCE_DIR / "dataset_preparation.json"),
               "--root", str(ROOT), "--inputs", str(INPUT_ROOT), "--cache", str(CACHE),
               "--part", str(PART_INDEX), "--source-budget-gib", str(SOURCE_BUDGET_GIB),
               "--output-limit-gib", str(OUTPUT_LIMIT_GIB), "--reserve-gib", str(RESERVE_GIB)]
    run_logged(command, action, env)

execute("plan")
'''

REVIEW = '''
# Optional. Keep notebook and outputs private. Review train/dev only.
SHOW_REVIEW = False
REVIEW_SPLIT = "dev"  # "train" or "dev"
REVIEW_OFFSET = 0
REVIEW_COUNT = 8
# Fill only after listening. Key = printed recording ID. Values are booleans.
# Example: {"recording_id": {"single_speaker": True, "reference_ok": True, "audible_noise": False}}
REVIEW_DECISIONS = {}

if SHOW_REVIEW or REVIEW_DECISIONS:
    import base64
    import html
    from IPython.display import HTML, display
    if REVIEW_SPLIT not in ("train", "dev"):
        raise ValueError("Manual review is restricted to train/dev")
    catalog = max(ROOT.glob("catalog-*/PRIVATE-candidates.jsonl"), key=lambda path: path.stat().st_mtime)
    with catalog.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    rows = sorted((row for row in rows if row["split"] == REVIEW_SPLIT),
                  key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest())
    by_id = {row["id"]: row for row in rows}
    roots = [ROOT] + [path.parent for path in INPUT_ROOT.rglob("cft-plan.json")]
    paths = {path.name: path for root in roots for path in (root / "shards").glob("*")
             if (path / "receipt.json").is_file()}
    if SHOW_REVIEW:
        for row in rows[REVIEW_OFFSET:REVIEW_OFFSET + REVIEW_COUNT]:
            with (paths[row["shard_id"]] / "audio.tar").open("rb") as stream:
                stream.seek(row["audio_offset"])
                data = stream.read(row["audio_bytes"])
            if hashlib.sha256(data).hexdigest() != row["flac_sha256"]:
                raise RuntimeError("Review audio digest mismatch")
            player = base64.b64encode(data).decode("ascii")
            display(HTML(f"<b>{html.escape(row['id'])}</b><br>{html.escape(row['text_original'])}<br>"
                         f"<audio controls preload='none' src='data:audio/flac;base64,{player}'></audio>"))
    if REVIEW_DECISIONS:
        entries = []
        for key, decision in REVIEW_DECISIONS.items():
            if key not in by_id or set(decision) != {"single_speaker", "reference_ok", "audible_noise"} or not all(type(v) is bool for v in decision.values()):
                raise ValueError("Use a displayed recording ID and three boolean review fields")
            row = by_id[key]
            entries.append({"id": key, "split": row["split"], "waveform_sha256": row["waveform_sha256"], **decision})
        target = catalog.parent / f"PRIVATE-listening-review-{uuid.uuid4().hex[:12]}.json"
        target.write_text(json.dumps({"catalogue_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest(),
                                     "reviewed": entries}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved private listening review for {len(entries)} recording(s): {target}")
'''


def build(group, number, title, description):
    source_budget = json.loads(SOURCES["dataset_preparation.json"].read_text())["groups"][group]["source_budget_gib"]
    path = ROOT / "notebooks" / f"{number}_surt_cft_{group}_kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"nbformat": 4, "nbformat_minor": 5}
    steps = []
    def add(kind, source):
        steps.append(cell(kind, source, len(steps)))

    add("markdown", f"""
    # Notebook {number} — SURT CFT dataset preparation: {title}

    {description}

    **Kaggle settings:** CPU, Internet on, private notebook/output. No Icefall checkout, GPU, pretrained weight or CV27 download is needed. The workflow embeds its pinned source and creates an isolated CPU environment. Keep all dataset outputs private under the applicable access conditions.

    Run sections 1–5 in order. If the plan has multiple parts, save each completed part with **Save Version with Files**, attach the previous output(s) to a fresh session or a private copy of this notebook, change only `PART_INDEX` and repeat. Keep the saved plan and all shard outputs. The catalogue distinguishes complete and partial coverage. The joint four-group split is frozen in the later assembly step.
    """)
    add("markdown", "## 1. Settings\n\nChoose one numbered part. The plan cell prints the available parts. The source budget packs input shard sizes; the output limit reserves space for the actual FLAC files, logs and intermediate data. Neither value limits the total corpus across sessions.")
    add("code", f'''from pathlib import Path
GROUP = {group!r}
GIGASPEECH_SUBSET = "s"  # Relevant only for GigaSpeech: xs, s, or m. Keep fixed within a plan.
PART_INDEX = 1  # Increase after saving each part; repeat to resume an interrupted part.
SOURCE_BUDGET_GIB = {source_budget}  # Part planning only; keep fixed within a plan.
OUTPUT_LIMIT_GIB = 12  # Maximum new local audio output in this session.
RESERVE_GIB = 2  # Free-space reserve.
INPUT_ROOT = Path("/kaggle/input")  # Add previous private output(s) here before running.
''')
    add("markdown", "## 2. Install the pinned CPU environment and embedded project source\n\nThe next generated cell is self-contained. It checks every source digest, creates an isolated virtual environment and records dependency versions. No secret is written into the notebook or its files.")
    add("code", embedded_source() + SETUP)
    add("markdown", "## 3. Resolve the immutable source plan\n\nThis reads only repository metadata, including exact file sizes and LFS SHA-256 values. Matching plans in mounted outputs are reused. GigaSpeech requires the Kaggle Secret `HF_TOKEN`; grant this notebook access after completing the dataset access request on Hugging Face. The public datasets use anonymous access.")
    add("code", RUNNER)
    add("markdown", "## 4. Download and prepare the selected part\n\nOne verified source Parquet shard at a time is downloaded to temporary storage. Audio is decoded, downmixed, actually resampled to 16 kHz, checked and stored losslessly as PCM16 FLAC in an indexed tar file. The raw reference, normalized reference, source identity, hashes and measured duration are preserved in private manifests. Invalid rows are counted with reasons and duration when available. Completed shard directories are verified and reused on rerun. Live progress and complete logs are available in the cell output and `logs/`. If storage is exhausted, save verified shards and resume the same part in a fresh session with those outputs mounted.")
    add("code", 'execute("prepare")')
    add("markdown", "## 5. Build the portable catalogue and review report\n\nThe catalogue scans current and mounted compatible shards, verifies their receipts, and checks exact audio, recording, source and reported speaker collisions across splits. Test has priority over dev, and dev over train. It assigns fixed synthetic-noise recipes only when the complete compatible MUSAN bank is available, and saves an actual FLAC preview for each available split. The base audio is stored once. The shared `cft_audio.py` reader resolves recipes and renders the 16 kHz noisy variant. Missing source tasks are reported explicitly. This is a within-corpus candidate inventory; global split freeze, reference review and near-duplicate screening across corpora remain separate.")
    add("code", 'execute("catalog")')
    add("markdown", "## 6. Optional private listening review\n\nUse the fixed ID order to inspect train/dev recordings and save explicit decisions. For GigaSpeech, a podcast or YouTube source alone proves neither audible noise nor absence of another speaker. Only records verified under the eventual selection policy may be used for natural-noise training/evaluation. These decisions are saved separately for that later audit. Clear the audio display before publishing anything.")
    add("code", REVIEW)
    add("markdown", "## 7. Save and resume\n\n- In **Output**, locate `cft-data/` under `/kaggle/working`. Save Version with Files in a private notebook. Do not select a mode that reruns all cells with stale settings.")
    steps[-1]["source"] += ["\n- Share only the small `dataset-review.json` in the latest `catalog-*` directory. Keep `PRIVATE-candidates.jsonl`, `PRIVATE-noise.jsonl`, audio shards, receipts, plan, source and listening reviews private.\n", "- For the next part, mount all prior required saved outputs with Add Input. Set `PART_INDEX` to the next part or repeat the interrupted part. If a version cannot be mounted, use a separate private notebook copy/output for that part. The plan ID and receipts must match.\n", "- A `source_complete: true` report means the selected source shards are complete. It does not certify the final global splits or authorize training.\n"]
    notebook.update(cells=steps, nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python"}, "kaggle": {"accelerator": "none", "isInternetEnabled": True}})
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    for group, values in NOTEBOOKS.items():
        build(group, *values)
