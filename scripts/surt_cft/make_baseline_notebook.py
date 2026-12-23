"""Generate standalone Notebook 43 from pinned CFT baseline sources."""

import json
from make_notebooks import ROOT, SETUP, cell, embedded_source

SOURCES = {
    "baseline.py": ROOT / "scripts/surt_cft/baseline.py",
    "baseline_data.py": ROOT / "scripts/surt_cft/baseline_data.py",
    "cft_baseline.py": ROOT / "src/streaming_asr/models/cft_baseline.py",
    "cft_metrics.py": ROOT / "src/streaming_asr/metrics/cft.py",
    "bilingual_tokenizer.py": ROOT / "src/streaming_asr/models/bilingual_tokenizer.py",
    **{name + ".py": ROOT / "src/streaming_asr/datasets" / (name + ".py")
       for name in ("cft_audio", "cft_mounted_audio", "cft_assembly_audio")},
    "baseline.json": ROOT / "configs/surt_cft/baseline.json",
    "dataset_preparation.json": ROOT / "configs/surt_cft/dataset_preparation.json",
    "requirements-data.txt": ROOT / "configs/surt_cft/requirements-data.txt",
    "requirements-kaggle.txt": ROOT / "configs/surt_base/requirements-kaggle.txt",
}

SETTINGS = '''from pathlib import Path
import os
import re
import uuid
os.umask(0o077)
RUN_ID = globals().get("RUN_ID", "baseline-" + uuid.uuid4().hex[:12])
if not re.fullmatch(r"[a-z0-9][a-z0-9-]{5,63}", RUN_ID):
    raise ValueError("Choose a unique, path-safe RUN_ID")
INPUT_ROOT = Path("/kaggle/input")
FREEZE_REPORT_OVERRIDE = ""  # Exact data-freeze.json, only if discovery fails.
TOKENIZER_OVERRIDE = ""  # Exact bilingual-surt-tokenizer.zip or extracted tokenizer directory.
LIBRI_OVERRIDE = ""  # Original victorling/librispeech-clean directory, if needed.
BASE_OVERRIDE = ""  # Optional mounted official English Base .pt, pin is always verified.
print("Run:", RUN_ID)
'''

CPU_RUN = '''PCM_CACHE = Path("/tmp/cft-baseline-pcm") / RUN_ID
run_logged([str(PYTHON), "-u", str(SOURCE_DIR / "baseline_data.py"),
            "--root", str(ROOT), "--inputs", str(INPUT_ROOT), "--config", str(SOURCE_DIR / "baseline.json"),
            "--cache", str(PCM_CACHE), "--freeze-override", FREEZE_REPORT_OVERRIDE,
            "--tokenizer-override", TOKENIZER_OVERRIDE, "--libri-override", LIBRI_OVERRIDE], "prepare-dev", ENV)
'''

GPU_SETUP = '''# Keep the proven audio preparation runtime separate from the model environment.
import tempfile
CFG = json.loads((SOURCE_DIR / "baseline.json").read_text())
GPU_RUNTIME = Path("/tmp/cft-surt-model-runtime") / f"python-{PYTHON_VERSION}-torch231"
GPU_VENV = GPU_RUNTIME / "venv"
GPU_PYTHON = GPU_VENV / "bin/python"
ICE = GPU_RUNTIME / "icefall"
GPU_RUNTIME.mkdir(parents=True, exist_ok=True)
if shutil.disk_usage(ROOT).free < 6 * 1024**3 or shutil.disk_usage(GPU_RUNTIME).free < 6 * 1024**3:
    raise RuntimeError("Free at least 6 GiB in working and temporary storage for the pinned GPU environment and checkpoints")
if not GPU_PYTHON.is_file() or probe([str(GPU_PYTHON), "-c", "import platform; print(platform.python_version())"]) != PYTHON_VERSION:
    if GPU_VENV.exists():
        GPU_VENV.rename(GPU_RUNTIME / f"venv.incomplete-{uuid.uuid4().hex[:8]}")
    run_logged([str(UV), "venv", "--seed", "--python", PYTHON_VERSION, str(GPU_VENV)], "gpu-venv", ENV)
if probe([str(GPU_PYTHON), "-m", "pip", "--version"]) is None:
    run_logged([str(UV), "pip", "install", "--python", str(GPU_PYTHON), "pip"], "gpu-pip-bootstrap", ENV)
gpu_pins = dict(line.split("==") for line in SOURCES["requirements-kaggle.txt"].splitlines() if line and not line.startswith("#"))
version_command = [str(GPU_PYTHON), "-c", version_code, *gpu_pins]
check = probe(version_command)
if check is None or json.loads(check) != gpu_pins:
    run_logged([str(GPU_PYTHON), "-m", "pip", "install", "--no-cache-dir", "-r", str(SOURCE_DIR / "requirements-kaggle.txt"),
                "--extra-index-url", "https://download.pytorch.org/whl/cu121",
                "-f", "https://k2-fsa.github.io/k2/cuda.html", "-f", "https://csukuangfj.github.io/kaldifeat/cuda.html"], "gpu-install", ENV)
run_logged([str(GPU_PYTHON), "-m", "pip", "check"], "gpu-pip-check", ENV)
if json.loads(subprocess.check_output(version_command, text=True, env=ENV)) != gpu_pins:
    raise RuntimeError("GPU runtime did not match the pinned packages")
if not ICE.is_dir():
    stage = Path(tempfile.mkdtemp(prefix="icefall-fetch-", dir=GPU_RUNTIME))
    run_logged(["git", "init", str(stage)], "icefall-init", ENV)
    run_logged(["git", "-C", str(stage), "fetch", "--no-tags", "--depth=1", "https://github.com/k2-fsa/icefall.git", CFG["icefall_revision"]], "icefall-fetch", ENV)
    run_logged(["git", "-C", str(stage), "checkout", "--detach", "FETCH_HEAD"], "icefall-checkout", ENV)
    stage.rename(ICE)
if probe(["git", "-C", str(ICE), "rev-parse", "HEAD"]) != CFG["icefall_revision"]:
    raise RuntimeError("Icefall pin mismatch; use a fresh session")
if subprocess.check_output(["git", "-C", str(ICE), "status", "--porcelain", "--untracked-files=no"], text=True, env=ENV).strip():
    raise RuntimeError("Icefall has tracked modifications; use a clean session")
GPU_ENV = ENV.copy()
GPU_ENV.update(CUDA_VISIBLE_DEVICES="0", PYTHONNOUSERSITE="1", PYTHONPATH=f"{SOURCE_DIR}:{ICE}")
libs = subprocess.check_output([str(GPU_PYTHON), "-c", 'from pathlib import Path; import sysconfig; p=Path(sysconfig.get_path("purelib"))/"nvidia"; print(":".join(str(d) for d in sorted(p.glob("*/lib"))))'], text=True, env=ENV).strip()
GPU_ENV["LD_LIBRARY_PATH"] = libs + (":" + ENV["LD_LIBRARY_PATH"] if ENV.get("LD_LIBRARY_PATH") else "")
run_logged(["nvidia-smi"], "gpu-device", GPU_ENV)
# Obtain only the official checkpoint (no corpus or old Persian weights).
def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
BASE_PT = Path(BASE_OVERRIDE) if BASE_OVERRIDE else ROOT / "official-base.pt"
if not BASE_PT.is_file():
    if BASE_OVERRIDE:
        raise FileNotFoundError("BASE_OVERRIDE is not a readable official checkpoint")
    url = f'https://huggingface.co/{CFG["model_repo"]}/resolve/{CFG["model_revision"]}/{CFG["official_asset"]}'
    partial = ROOT / f"official-base.{uuid.uuid4().hex[:8]}.partial"
    run_logged(["curl", "--fail", "--location", "--retry", "3", "--max-time", "1800", "--output", str(partial), url], "official-model-download", GPU_ENV)
    if digest_file(partial) != CFG["official_sha256"]:
        raise RuntimeError(f"Official model digest mismatch; preserved {partial.name}")
    partial.rename(BASE_PT)
if digest_file(BASE_PT) != CFG["official_sha256"]:
    raise RuntimeError("Official English SURT Base checkpoint SHA-256 differs")
print("Pinned official SURT checkpoint, model environment and Icefall checkout verified", flush=True)
'''

RUNNER = '''def execute_baseline(action):
    run_logged([str(GPU_PYTHON), "-u", str(SOURCE_DIR / "baseline.py"), "--action", action,
                "--root", str(ROOT), "--icefall", str(ICE), "--checkpoint", str(BASE_PT),
                "--cache", str(PCM_CACHE), "--source", str(SOURCE_DIR)], action, GPU_ENV)

execute_baseline("initialize")'''


def main():
    path = ROOT / "notebooks/43_surt_cft_baseline_kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cells = []

    def add(kind, source):
        cells.append(cell(kind, source, len(cells)))

    add("markdown", """# Notebook 43 — SURT CFT original and bilingual baselines

    Evaluate A0 (official English Base checkpoint and original English tokenizer) and A0+ (the same English weights extended to 973 output IDs, before training). Measure four fixed 64-clip Dev panels with the extracted single-speaker recognizer and the full two-branch SURT model. Use exactly the Notebook 41 freeze and Notebook 42 tokenizer. Both model paths use the pinned native Icefall greedy decoder, one symbol per frame, FP32, 16 kHz/80-bin Fbank. Test is untouched. No training or optimizer is used.

    **Fresh private Kaggle GPU session (T4 or P100), Internet on.** Attach the final private outputs of Notebooks 37 (Neyshekar and MUSAN), 38 (LibriSpeech prepared manifests), 39 (GigaSpeech), 40 (corrected CV27 shards), 41 (frozen evaluation manifests), 42 (bilingual tokenizer ZIP/artifact), and the original Kaggle `victorling/librispeech-clean` dataset. Attach all parts if saved separately. No CV27 archive or raw GigaSpeech download is needed. Sources are embedded; no project Git SHA or Secret is required. Only the official English checkpoint and pinned environment/Icefall are downloaded. Expect roughly 25–60 minutes depending on mount, download and GPU speed. The 256 rendered Dev clips are verified in a small temporary PCM cache.
    """)
    add("markdown", "## 1. Settings\n\nUse the generated unique RUN_ID. Keep it when rerunning completed cells in the same session. Use a fresh RUN_ID for a new independent attempt. Overrides are needed only if automatic discovery fails.")
    add("code", SETTINGS)
    add("markdown", "## 2. Prepare the isolated audio environment\n\nVerify the embedded sources. Install the exact Notebook 40/41 audio preparation environment to reproduce the frozen waveform digests, independently of the GPU environment.")
    setup = SETUP.replace('ROOT = Path("/kaggle/working/cft-data") / (GROUP + "-" + GIGASPEECH_SUBSET if GROUP == "gigaspeech" else GROUP)',
                          'ROOT = Path("/kaggle/working/cft-data/baselines") / RUN_ID')
    setup = setup.replace('Path("/tmp/cft-dataset-runtime") / ROOT.name', 'Path("/tmp/cft-dataset-runtime") / "baseline-audio"')
    setup = setup.replace('(ROOT / "cft-plan.json").exists() or (ROOT / "shards").exists() or any(ROOT.glob("catalog-*"))',
                          '(ROOT / "inputs-review.json").exists() or (ROOT / "transfer-review.json").exists() or (ROOT / "tokenizer").exists()')
    add("code", embedded_source(SOURCES) + setup)
    add("markdown", "## 3. Verify and render the frozen four Dev panels\n\nFind the exact data freeze, Dev/noise manifest and tokenizer package by SHA-256. Resolve required prepared shards and verify each selected waveform, including deterministic synthetic noise. The 256 clips are rendered only once in the temporary cache. No source corpus is copied and no Test references or audio are opened. Progress and the full log appear during the cell; a small inputs-review.json records completion.")
    add("code", CPU_RUN)
    add("markdown", "## 4. Set up native Icefall and verify the official English Base checkpoint\n\nInstall the pinned GPU runtime, check out the exact Icefall revision and get the pinned official checkpoint. The runtime exposes one GPU. Logs show setup progress; a cached, verified checkpoint can be reused. No earlier Persian training checkpoints are inputs.")
    add("code", GPU_SETUP)
    add("markdown", "## 5. Audit the model and create the A0+ starting weights\n\nStrictly load the official full model and extract its exact recognizer state. Expand only vocabulary-dependent predictor embedding, joiner, simple AM/LM and full CTC rows. Verify all 500 English rows and vocabulary-independent tensor bytes, initialize 473 appended rows using seeded native factory defaults, save both A0+ model files, and strictly reload each. Inspect transfer-review.json before evaluation. Any unexpected key, shape or dtype stops the cell.")
    add("code", RUNNER)
    add("markdown", "## 6. Evaluate the extracted single-speaker recognizer\n\nRun A0 and unrestricted A0+ over identical real Dev data. Use the same native search and Fbank, and check English-restricted logits on one clip per group plus restricted greedy token parity on all 256 clips. The restricted check is a compatibility diagnostic; reported A0+ WER/CER use all 973 output IDs. Per-group progress is printed every eight clips.")
    add("code", 'execute_baseline("single")')
    add("markdown", "## 7. Evaluate the full two-branch SURT model\n\nUse the official mask encoder, both recognition branches and the joint layer. Score the reference against the minimum word-error assignment, including every extra word from the other branch as an insertion. Character errors use the same assignment. Repeat the restricted English parity check and score unrestricted A0+. No multi-speaker or streaming claim is made from these panels.")
    add("code", 'execute_baseline("full")')
    add("markdown", "## 8. Report and save\n\nThe table contains eight architecture/group rows, each with A0 and A0+ WER/CER and percentage-point deltas. Reports include substitution, deletion, insertion, reference counts, empty outputs, noise and prompt strata, Persian ZWNJ sensitivity, runtime and checkpoint provenance. Keep the output private. Share only the three aggregate reviews below. Save Version with Files to retain the selected A0+ initialization and baseline evidence for Stage 1.")
    add("code", '''execute_baseline("report")
from IPython.display import FileLink, display
for name in ("inputs-review.json", "transfer-review.json", "baseline-review.json", "A0-plus-single.pt", "A0-plus-full.pt"):
    path = ROOT / name
    print(f"{name} | {path.stat().st_size:,} bytes", flush=True)
    display(FileLink(str(path)))''')
    notebook.update(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python"}, "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}})
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
