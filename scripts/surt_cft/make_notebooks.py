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
MOUNTED_SOURCES = {
    **SOURCES,
    "prepare_mounted.py": ROOT / "scripts/surt_cft/prepare_mounted.py",
    "cft_mounted_audio.py": ROOT / "src/streaming_asr/datasets/cft_mounted_audio.py",
    "mounted_inputs.json": ROOT / "configs/surt_cft/mounted_inputs.json",
}
NOTEBOOKS = {
    "neyshekar": (37, "Persian noisy speech — Neyshekar v6 and MUSAN",
                  "All official Neyshekar splits plus the noise-only MUSAN subset. The output stores 16 kHz base speech, a split-disjoint noise bank, deterministic noise recipes and rendered noise previews. The shared reader renders noisy speech on demand without storing duplicate waveforms. Attach the part containing MUSAN to later notebooks that need synthetic noise."),
    "librispeech": (38, "English clean speech — LibriSpeech replay",
                    "Attach `victorling/librispeech-clean` by Add Input. The four complete clean splits are verified by ID and reference. Native FLAC stays in the read-only mount; the output contains verified manifests and receipts, not duplicated speech. Attach the Neyshekar/MUSAN output to generate noisy English replay recipes."),
    "gigaspeech": (39, "English noisy speech — GigaSpeech candidates",
                    "Attach `xooldude/gigaspeechtest` by Add Input. Test must contain the complete 25,619-row Arrow split with embedded audio. Only Dev and the S training subset are downloaded from the pinned Hugging Face source. Test is prepared from the mounted Arrow into the existing verified shard format. The first part uses the mounted Test; later parts download Dev/Train. All natural-noise examples remain candidates pending the review and global audit."),
}


def cell(kind, source, index):
    result = {"cell_type": kind, "id": f"cft-{index:02d}", "metadata": {},
              "source": textwrap.dedent(source).strip().splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def embedded_source(sources=SOURCES):
    # Use adjacent string literals so the generated cell is readable and the files
    # are reproduced byte for byte, without a Git checkout or external loader.
    lines = ["# Generated from the project source. No edits are needed here.", "SOURCES = {"]
    for name, path in sources.items():
        lines.append(f"    {name!r}: (")
        lines.extend(f"        {line!r}" for line in path.read_text(encoding="utf-8").splitlines(keepends=True))
        lines.append("    ),")
    lines.append("}")
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()}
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
RUNTIME_PINS = json.loads(SOURCES["dataset_preparation.json"])["runtime"]
PYTHON_VERSION = RUNTIME_PINS["python"]
UV_VERSION = RUNTIME_PINS["uv"]
# A dedicated runtime path avoids reusing the incomplete ensurepip-based venv.
RUNTIME = Path("/tmp/cft-dataset-runtime") / ROOT.name / f"uv-{UV_VERSION}-python-{PYTHON_VERSION}"
TOOLS = RUNTIME / "tools"
UV = TOOLS / "bin/uv"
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
           HF_HUB_DOWNLOAD_TIMEOUT="120", HF_HUB_ETAG_TIMEOUT="30", TQDM_MININTERVAL="3",
           UV_LINK_MODE="copy", UV_NO_CACHE="1", UV_NO_PROGRESS="1")
# Prevent an unrelated inherited token from being sent to a public dataset.
ENV.pop("HF_TOKEN", None)
ENV["HF_HOME"] = str(RUNTIME / "hf-home")
ENV["UV_PYTHON_INSTALL_DIR"] = str(RUNTIME / "python")
RUNTIME.mkdir(parents=True, exist_ok=True)

for name, content in SOURCES.items():
    if hashlib.sha256(content.encode("utf-8")).hexdigest() != SOURCE_HASHES[name]:
        raise RuntimeError(f"Embedded source digest mismatch: {name}")

changed = [name for name, content in SOURCES.items()
           if (SOURCE_DIR / name).exists() and (SOURCE_DIR / name).read_bytes() != content.encode("utf-8")]
if changed:
    if (ROOT / "cft-plan.json").exists() or (ROOT / "shards").exists() or any(ROOT.glob("catalog-*")):
        raise RuntimeError("Existing data belongs to another source version. Save those outputs and use a fresh session.")
    # A previous setup-only failure has no data plan to invalidate. Keep its source and logs.
    preserved = ROOT / f"source.preserved-{ATTEMPT}"
    SOURCE_DIR.rename(preserved)
    SOURCE_DIR.mkdir()
    print(f"Preserved previous setup source: {preserved}", flush=True)
for name, content in SOURCES.items():
    path = SOURCE_DIR / name
    if not path.exists():
        path.write_bytes(content.encode("utf-8"))

def probe(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, env=ENV)
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


uv_version = probe([str(UV), "--version"])
if not uv_version or uv_version.split()[:2] != ["uv", UV_VERSION]:
    # Install only the pinned uv tool using the Kaggle kernel's existing pip.
    # uv creates and installs into the target environment without ensurepip.
    run_logged([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check",
                "--upgrade", "--target", str(TOOLS), f"uv=={UV_VERSION}"], "install-uv", ENV)
    uv_version = probe([str(UV), "--version"])
if not uv_version or uv_version.split()[:2] != ["uv", UV_VERSION]:
    raise RuntimeError("Pinned uv executable is unavailable")

python_probe = [str(PYTHON), "-c", "import platform, sys; print(platform.python_version() if sys.prefix != sys.base_prefix else '')"]
if probe(python_probe) != PYTHON_VERSION:
    if VENV.exists():
        VENV.rename(RUNTIME / f"venv.incomplete-{ATTEMPT}")
    run_logged([str(UV), "venv", "--python", PYTHON_VERSION, str(VENV)], "uv-venv", ENV)
if probe(python_probe) != PYTHON_VERSION:
    raise RuntimeError("Pinned virtual-environment Python is unavailable")

pins = dict(line.split("==") for line in SOURCES["requirements-data.txt"].splitlines()
            if line and not line.startswith("#"))
version_code = "import importlib.metadata as m, json, sys; print(json.dumps({n: m.version(n) for n in sys.argv[1:]}))"
version_command = [str(PYTHON), "-c", version_code, *pins]
check = probe(version_command)
if check is None or json.loads(check) != pins:
    run_logged([str(UV), "pip", "install", "--python", str(PYTHON), "--only-binary", ":all:", "-r",
                str(SOURCE_DIR / "requirements-data.txt")], "uv-install", ENV)
run_logged([str(UV), "pip", "check", "--python", str(PYTHON)], "uv-pip-check", ENV)
actual = json.loads(subprocess.check_output(version_command, text=True, env=ENV))
if actual != pins:
    raise RuntimeError("Preparation environment does not match the direct dependency pins")
freeze = subprocess.check_output([str(UV), "pip", "freeze", "--python", str(PYTHON)], text=True, env=ENV)
(LOGS / f"environment.{ATTEMPT}.txt").write_text(f"Python {PYTHON_VERSION}\\n{uv_version}\\n{freeze}", encoding="utf-8")
print(f"Prepared CPU environment: Python {PYTHON_VERSION}, {uv_version}", flush=True)
print("Working storage free:", round(shutil.disk_usage(ROOT).free / 1024**3, 2), "GiB")
print("Temporary storage free:", round(shutil.disk_usage(RUNTIME).free / 1024**3, 2), "GiB")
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


MOUNTED_RUNNER = RUNNER.replace('str(SOURCE_DIR / "prepare_data.py")', 'str(SOURCE_DIR / "prepare_mounted.py")').replace(
    '"--root", str(ROOT),', '"--mounted-config", str(SOURCE_DIR / "mounted_inputs.json"),\n               "--mount-override", MOUNT_OVERRIDE, "--root", str(ROOT),')

MOUNTED_REVIEW = REVIEW.replace(
    '''            with (paths[row["shard_id"]] / "audio.tar").open("rb") as stream:
                stream.seek(row["audio_offset"])
                data = stream.read(row["audio_bytes"])
            if hashlib.sha256(data).hexdigest() != row["flac_sha256"]:
                raise RuntimeError("Review audio digest mismatch")''',
    '''            if row.get("storage") == "mounted_flac":
                owner, slug = row["mounted_dataset_ref"].split("/", 1)
                candidates = [Path(MOUNT_OVERRIDE)] if MOUNT_OVERRIDE else [INPUT_ROOT / "datasets" / owner / slug, INPUT_ROOT / owner / slug, INPUT_ROOT / slug]
                mounts = {p.resolve(): p for p in candidates if p.is_dir()}
                if len(mounts) != 1:
                    raise RuntimeError("Attach the original LibriSpeech mount or set MOUNT_OVERRIDE")
                data = (next(iter(mounts.values())) / row["mounted_relative_path"]).read_bytes()
                expected = row["original_sha256"]
            else:
                folder = paths[row["shard_id"]]
                archive = folder / "audio.tar"
                if archive.is_file():
                    with archive.open("rb") as stream:
                        stream.seek(row["audio_offset"])
                        data = stream.read(row["audio_bytes"])
                else:
                    matches = list(folder.rglob(row["audio_member"]))
                    if len(matches) != 1:
                        raise RuntimeError("Missing or ambiguous extracted FLAC member")
                    data = matches[0].read_bytes()
                expected = row["flac_sha256"]
            if hashlib.sha256(data).hexdigest() != expected:
                raise RuntimeError("Review audio digest mismatch")''')


def build(group, number, title, description):
    config = json.loads(SOURCES["dataset_preparation.json"].read_text())
    source_budget = config["groups"][group]["source_budget_gib"]
    storage = config["kaggle_storage"]
    mounted = group != "neyshekar"
    path = ROOT / "notebooks" / f"{number}_surt_cft_{group}_kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"nbformat": 4, "nbformat_minor": 5}
    steps = []
    def add(kind, source):
        steps.append(cell(kind, source, len(steps)))

    add("markdown", f"""
    # Notebook {number} — SURT CFT dataset preparation: {title}

    {description}

    **Kaggle settings:** CPU, Internet on, private notebook/output. No Icefall checkout, GPU, pretrained weight or CV27 download is needed. The workflow embeds its pinned source and creates an isolated CPU environment. Keep all dataset outputs private under the applicable access conditions.

    Run sections 1–5 in order. If the plan has multiple parts, save each completed part with **Save Version with Files**, attach the previous output(s) to a fresh session or a private copy of this notebook, set `PART_INDEX` to `next_part_index` from the last report and repeat. If a part stopped before completion, this points to the same part. Keep the saved plan and all shard outputs. The catalogue distinguishes complete and partial coverage. The joint four-group split is frozen in the later assembly step.
    """)
    add("markdown", "## 1. Settings\n\nChoose one numbered part. The plan cell prints the available parts. Defaults are sized for an 18 GB session: 8 GiB of planned source shards, 9 GiB of local audio tar output and 2 GiB reserved free space. Only one source shard is downloaded at a time. Neither budget limits the total corpus across sessions.")
    settings = f'''from pathlib import Path
GROUP = {group!r}
GIGASPEECH_SUBSET = "s"  # Relevant only for GigaSpeech: xs, s, or m. Keep fixed within a plan.
PART_INDEX = 1  # Increase after saving each part; repeat to resume an interrupted part.
SOURCE_BUDGET_GIB = {source_budget}  # Part planning only; keep fixed within a plan.
OUTPUT_LIMIT_GIB = {storage["output_limit_gib"]}  # Maximum local FLAC tar data in this session.
RESERVE_GIB = {storage["reserve_gib"]}  # Free-space reserve.
INPUT_ROOT = Path("/kaggle/input")  # Add previous private output(s) here before running.
'''
    if mounted:
        settings += '\nMOUNT_OVERRIDE = ""  # Set only if the expected Kaggle input mount cannot be discovered.\n'
    add("code", settings)
    add("markdown", "## 2. Install the pinned CPU environment and embedded project source\n\nThe next generated cell is self-contained. It checks every source digest, creates an isolated Python 3.12.10 environment with pinned uv 0.8.22 without ensurepip, installs binary packages and records dependency versions. A previous incomplete setup-only source is preserved automatically. No secret is written into the notebook or its files.")
    if mounted:
        setup = SETUP.replace('ROOT.mkdir(parents=True, exist_ok=True)', 'ROOT = ROOT.with_name(ROOT.name + "-mounted")\nROOT.mkdir(parents=True, exist_ok=True)', 1)
        add("code", embedded_source(MOUNTED_SOURCES) + setup)
    else:
        add("code", embedded_source() + SETUP)
    if mounted:
        plan_note = ("Attach the original LibriSpeech Input before running. The plan checks all official split counts, exact pairs of FLAC IDs and chapter references, and speaker independence. The verified index is kept in small manifest chunks. No Hugging Face token or corpus download is required."
                     if group == "librispeech" else "Attach the GigaSpeech Test Arrow Input. The plan verifies the ten mounted files, embedded audio, exact distinct Test row count and file SHA-256 values before listing only Dev and Train from Hugging Face. Add the approved secret `HF_TOKEN` for GigaSpeech access. Existing compatible plans are reused.")
        add("markdown", "## 3. Verify the mounted source and resolve the immutable plan\n\n" + plan_note)
        add("code", MOUNTED_RUNNER)
    else:
        add("markdown", "## 3. Resolve the immutable source plan\n\nThis reads only repository metadata, including exact file sizes and LFS SHA-256 values. Matching plans in mounted outputs are reused. GigaSpeech requires the Kaggle Secret `HF_TOKEN`; grant this notebook access after completing the dataset access request on Hugging Face. The public datasets use anonymous access.")
        add("code", RUNNER)
    if mounted:
        prep_note = ("Read the mounted FLAC directly in bounded batches with concurrent I/O. Decode once to measure duration, validate signal and transcript, and calculate waveform/file hashes. Save only manifests and receipts; no waveform tar is created for LibriSpeech. Part 1 covers all local chunks, and completed chunks are reusable if the session is interrupted."
                     if group == "librispeech" else "Part 1 prepares the mounted Test Arrow audio into verified lossless FLAC shards. Other parts download only the pinned Dev/Train Parquet shards, one at a time, and prepare them as before. No Test download occurs. The 9 GiB local audio cap and 2 GiB free-space reserve apply to all parts.")
        add("markdown", "## 4. Prepare the selected part\n\n" + prep_note + " Live progress and full logs are available. Save completed shards and resume the same part if interrupted.")
    else:
        add("markdown", "## 4. Download and prepare the selected part\n\nOne verified source Parquet shard at a time is downloaded to temporary storage. Audio is decoded, downmixed, actually resampled to 16 kHz, checked and stored losslessly as PCM16 FLAC in an indexed tar file. The raw reference, normalized reference, source identity, hashes and measured duration are preserved in private manifests. Invalid rows are counted with reasons and duration when available. Completed shard directories are verified and reused on rerun. Live progress and complete logs are available in the cell output and `logs/`. If storage is exhausted, save verified shards and resume the same part in a fresh session with those outputs mounted.")
    add("code", 'execute("prepare")')
    catalog_note = "## 5. Build the portable catalogue and review report\n\nThe catalogue scans current and mounted compatible shards, verifies their receipts, and checks exact audio, recording, source and reported speaker collisions across splits. Test has priority over dev, and dev over train. It assigns fixed synthetic-noise recipes only when the complete compatible MUSAN bank is available, and saves an actual FLAC preview for each available split. The base audio is stored once. The shared `cft_audio.py` reader resolves recipes and renders the 16 kHz noisy variant. Missing source tasks, per-part completion and `next_part_index` are reported explicitly. This is a within-corpus candidate inventory; global split freeze, reference review and near-duplicate screening across corpora remain separate."
    if mounted:
        catalog_note = catalog_note.replace("`cft_audio.py`", "`cft_mounted_audio.py`")
    add("markdown", catalog_note)
    add("code", 'execute("catalog")')
    add("markdown", "## 6. Optional private listening review\n\nUse the fixed ID order to inspect train/dev recordings and save explicit decisions. For GigaSpeech, a podcast or YouTube source alone proves neither audible noise nor absence of another speaker. Only records verified under the eventual selection policy may be used for natural-noise training/evaluation. These decisions are saved separately for that later audit. Clear the audio display before publishing anything.")
    add("code", MOUNTED_REVIEW if mounted else REVIEW)
    add("markdown", "## 7. Save and resume\n\n- In **Output**, locate `cft-data/` under `/kaggle/working`. Save Version with Files in a private notebook. Do not select a mode that reruns all cells with stale settings.")
    steps[-1]["source"] += ["\n- Share only the small `dataset-review.json` in the latest `catalog-*` directory. Keep `PRIVATE-candidates.jsonl`, `PRIVATE-noise.jsonl`, audio shards, receipts, plan, source and listening reviews private.\n", "- For the next part, mount all prior required saved outputs with Add Input. Set `PART_INDEX` to `next_part_index` from the last `dataset-review.json`. A value equal to the old part means that part is incomplete. If section 4 stops due to disk space, run section 5 separately and save the completed shards before starting a fresh session. If a version cannot be mounted, use a separate private notebook copy/output for that part. The plan ID and receipts must match.\n", "- A `source_complete: true` report means the selected source shards are complete. It does not certify the final global splits or authorize training.\n"]
    if mounted:
        steps[-1]["source"].append("\n- Keep the original mounted dataset attached on resumed sessions. For LibriSpeech, also attach that original FLAC dataset to subsequent training and evaluation notebooks; the new manifests reference those files directly. Mounted Test for GigaSpeech is stored as prepared audio shards, so later model runs can use the completed prepared output. Attach compatible Notebook 37 MUSAN shards for LibriSpeech noisy replay; tar and automatically extracted FLAC layouts are both verified.\n")
    notebook.update(cells=steps, nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python"}, "kaggle": {"accelerator": "none", "isInternetEnabled": True}})
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", action="append", choices=tuple(NOTEBOOKS))
    args = parser.parse_args()
    for group in args.group or NOTEBOOKS:
        build(group, *NOTEBOOKS[group])
