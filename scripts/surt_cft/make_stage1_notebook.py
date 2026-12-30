"""Generate private standalone Notebook 44 for bounded, resumable CFT stages."""

import json
from make_notebooks import ROOT, SETUP, cell, embedded_source
from make_baseline_notebook import SOURCES as BASE_SOURCES, GPU_SETUP

SOURCES = {**BASE_SOURCES, "stage1_pcm.py": ROOT / "scripts/surt_cft/stage1_pcm.py", "stage1.json": ROOT / "configs/surt_cft/stage1.json",
           "stage1_data.py": ROOT / "scripts/surt_cft/stage1_data.py",
           "stage1_train.py": ROOT / "scripts/surt_cft/stage1_train.py"}

STAGE_SETTINGS = """STAGE = "S7"  # Use the same stage in all CPU and GPU sessions.
MIX_PCT = None  # Optional [EN-clean, EN-noisy, FA-clean, FA-noisy], integers totaling 100.
STAGE_HOURS = 470.0  # S7: 376 Persian hours from 384.02 eligible hours.
BLOCK_HOURS = 10.0
PLAN_OVERRIDE = ""  # Optional path to a matching plan/stage1-plan.json.
"""

SETTINGS = '''from pathlib import Path
import os
import json
import re
import uuid
os.umask(0o077)
''' + STAGE_SETTINGS + '''RUN_ID = globals().get("RUN_ID", STAGE.lower() + "-" + uuid.uuid4().hex[:12])
if not re.fullmatch(r"[a-z0-9][a-z0-9-]{5,63}", RUN_ID):
    raise ValueError("Choose a unique, path-safe RUN_ID")
INPUT_ROOT = Path("/kaggle/input")
BLOCKS_THIS_RUN = 15  # Review English retention before continuing with the remaining 32 blocks.
PARENT_REVIEW_OVERRIDE = ""  # Optional previous completed stage1-review.json.
SESSION_HOURS = 18.0 # Maximum wall-clock time per invocation, checked at block boundaries.
RESUME_STAGE1 = False  # True only when attaching the previous Notebook 44 output in a fresh session.
USE_PCM_CACHE = True  # Use mounted blocks and render missing blocks from the frozen Train sources.
PCM_REPORT_OVERRIDE = ""  # Optional exact path to pcm-cache-review.json.
RESUME_REPORT_OVERRIDE = "" # Exact stage1-progress.json if mounted predecessor is ambiguous.
INIT_REVIEW_OVERRIDE = ""   # Exact reviewed stage1-init-review.json if needed.
TRAIN_MANIFEST_OVERRIDE = ""
FREEZE_REPORT_OVERRIDE = ""
TOKENIZER_OVERRIDE = ""  # Optional exact path to the Notebook 42 bilingual-surt-tokenizer.zip.
LIBRI_OVERRIDE = ""
print(f"Run {RUN_ID} | {STAGE} | planned {STAGE_HOURS} audio hours | blocks {BLOCK_HOURS} h | this invocation {BLOCKS_THIS_RUN} blocks", flush=True)
'''

PREPARE = '''DEV_CACHE = Path("/tmp/cft-stage1-dev") / RUN_ID
TRAIN_CACHE = Path("/tmp/cft-stage1-pcm") / RUN_ID
# Later outputs also carry a copy of data-freeze.json, but only the original
# freeze directory contains both authoritative Dev and noise manifests.
FREEZE_SOURCE = FREEZE_REPORT_OVERRIDE
if not FREEZE_SOURCE:
    import hashlib
    freeze_pin = json.loads((SOURCE_DIR / "baseline.json").read_text())
    candidates = []
    for parent, directories, files in os.walk(INPUT_ROOT):
        directories[:] = [d for d in directories if d not in ("shards", "cv27-shards", "LibriSpeech", "clips", "source", "logs", "PRIVATE-blocks", "review-batches", "train-clean-100", "train-clean-360", "dev-clean", "test-clean", "pcm")]
        if {"data-freeze.json", "PRIVATE-dev.jsonl", "PRIVATE-noise.jsonl"} <= set(files):
            path = Path(parent) / "data-freeze.json"
            if hashlib.sha256(path.read_bytes()).hexdigest() == freeze_pin["data_freeze_report_sha256"]:
                candidates.append(path)
    if not candidates:
        raise FileNotFoundError("Attach Notebook 41 with its frozen Dev/noise manifests")
    FREEZE_SOURCE = str(sorted(candidates)[0])
run_logged([str(PYTHON), "-u", str(SOURCE_DIR / "baseline_data.py"),
            "--root", str(ROOT), "--inputs", str(INPUT_ROOT), "--config", str(SOURCE_DIR / "baseline.json"),
            "--cache", str(DEV_CACHE), "--freeze-override", FREEZE_SOURCE,
            "--tokenizer-override", TOKENIZER_OVERRIDE, "--libri-override", LIBRI_OVERRIDE], "prepare-dev", ENV)
command = [str(PYTHON), "-u", str(SOURCE_DIR / "stage1_data.py"), "--action", "prepare",
           "--root", str(ROOT), "--inputs", str(INPUT_ROOT), "--source", str(SOURCE_DIR), "--cache", str(TRAIN_CACHE),
           "--stage", STAGE, "--mix", json.dumps(MIX_PCT), "--plan-override", PLAN_OVERRIDE,
           "--parent-override", PARENT_REVIEW_OVERRIDE,
           "--stage-hours", str(STAGE_HOURS), "--block-hours", str(BLOCK_HOURS),
           "--init-override", INIT_REVIEW_OVERRIDE, "--train-override", TRAIN_MANIFEST_OVERRIDE,
           "--resume-override", RESUME_REPORT_OVERRIDE, "--libri-override", LIBRI_OVERRIDE]
if RESUME_STAGE1:
    command.append("--resume")
if USE_PCM_CACHE:
    command.append("--cached")
run_logged(command, "prepare-stage1", ENV)
print("Prepared plan:", ROOT / "stage1-plan-review.json", flush=True)
'''

GPU_CHECK = '''# Check the device used by training, not unrelated cards on the host.
import subprocess
import uuid

def check_stage1_gpu():
    for index in (0, 1):
        query = ["nvidia-smi", "-i", str(index),
                 "--query-gpu=uuid,pci.bus_id,name,inforom.checksum_validation",
                 "--format=csv,noheader"]
        result = subprocess.run(query, capture_output=True, text=True, timeout=30)
        log = LOGS / f"gpu-device-{index}.{uuid.uuid4().hex[:8]}.log"
        message = result.stdout + result.stderr + f"\\nExit {result.returncode}\\n"
        log.write_text(message, encoding="utf-8")
        print(f"GPU {index} | {log}\\n{message}", flush=True)
        if result.returncode == 14 or (result.returncode == 0 and result.stdout.rsplit(",", 1)[-1].strip().lower() == "invalid"):
            print(f"GPU {index} reported an infoROM fault. Checking the next device.", flush=True)
            continue
        if result.returncode != 0:
            raise RuntimeError(f"No usable GPU at index {index}. Check the log and use a fresh GPU session if needed.")
        fields = [part.strip() for part in result.stdout.strip().split(",")]
        if len(fields) != 4 or not fields[0].startswith("GPU-") or fields[-1].lower() not in ("valid", "[n/a]", "n/a"):
            raise RuntimeError(f"Unexpected GPU identity or infoROM status. See {log}")
        # Pin the physical device by UUID even when CUDA and NVML use different orders.
        GPU_ENV["CUDA_VISIBLE_DEVICES"] = fields[0]
        run_logged([str(GPU_PYTHON), "-u", "-c", """
import ctypes
import torch
import k2
import kaldifeat
ctypes.CDLL("libnvrtc.so.12")
if torch.version.cuda != "12.1" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("The pinned runtime needs one visible CUDA 12.1 device")
x = torch.ones((32, 32), device="cuda", requires_grad=True)
(x @ x).sum().backward()
torch.cuda.synchronize()
if not torch.all(x.grad == 64).item():
    raise RuntimeError("Unexpected CUDA gradient")
print("CUDA preflight passed |", torch.cuda.get_device_name(0), "|", torch.__version__)
"""], "gpu-cuda-preflight", GPU_ENV)
        return
    raise RuntimeError("Both GPU checks reported infoROM faults. Use a fresh Kaggle GPU session.")

check_stage1_gpu()
'''

RUNNER = '''def execute_stage1(action):
    if ROOT.name != RUN_ID:
        raise RuntimeError("RUN_ID changed. Repeat sections 2–4 before training.")
    plan = json.loads((ROOT / "plan/stage1-plan.json").read_text())
    if plan["stage"] != STAGE or plan["stage_hours"] != STAGE_HOURS or plan["block_hours"] != BLOCK_HOURS:
        raise ValueError("Restore the frozen stage settings or start a fresh run.")
    options = ["--stage", STAGE, "--mix", json.dumps(MIX_PCT),
               "--stage-hours", str(STAGE_HOURS), "--block-hours", str(BLOCK_HOURS)]
    if USE_PCM_CACHE and action == "report":
        run_logged([str(PYTHON), "-u", str(SOURCE_DIR / "stage1_pcm.py"), "--action", "summarize",
                    "--root", str(ROOT), "--inputs", str(INPUT_ROOT), "--source", str(SOURCE_DIR),
                    "--cache", str(TRAIN_CACHE), "--plan-id", plan["plan_id"], *options], "pcm-summarize", ENV)
    command = [str(GPU_PYTHON), "-u", str(SOURCE_DIR / "stage1_train.py"), "--action", action,
               "--root", str(ROOT), "--inputs", str(INPUT_ROOT), "--source", str(SOURCE_DIR), "--icefall", str(ICE),
               "--cache", str(TRAIN_CACHE), "--dev-cache", str(DEV_CACHE), "--audio-python", str(PYTHON),
               "--audio-ld-library-path", GPU_ENV.get("LD_LIBRARY_PATH", ""),
               "--blocks-this-run", str(BLOCKS_THIS_RUN), "--session-hours", str(SESSION_HOURS), *options]
    if USE_PCM_CACHE:
        command.extend(["--use-pcm-cache", "--override", PCM_REPORT_OVERRIDE,
                        "--parent-override", PARENT_REVIEW_OVERRIDE, "--libri-override", LIBRI_OVERRIDE,
                        "--init-override", INIT_REVIEW_OVERRIDE])
    run_logged(command, action, GPU_ENV)

execute_stage1("train")'''

REVIEW = '''import json

review = json.loads((ROOT / "stage1-review.json").read_text())
history = review["history"]
groups = ("FA-clean", "FA-noisy", "EN-clean", "EN-noisy")
print(f"{review['identity']['stage']} | {review['completed_blocks']}/{review['planned_blocks']} blocks | "
      f"Best block {review['best']['block']} | Latest update {review['optimizer_steps']:,}")
print("Block | " + " | ".join(f"{g} WER/CER" for g in groups) + " | English within limits")
for h in history:
    metrics = h["validation"]["groups"]
    scores = [f"{metrics[g]['wer']:.2%}/{metrics[g]['cer']:.2%}" for g in groups]
    print(h["block"], *scores, h["retention"]["within_proposed_margins"], sep=" | ")

issues = []
latest = history[-1]
if not latest["retention"]["within_proposed_margins"]:
    issues.append("Latest English WER exceeds a proposed retention margin.")
if len(history) >= 3 and all(not h["retention"]["within_proposed_margins"] for h in history[-3:]):
    issues.append("English retention exceeded the limits for three consecutive blocks.")
if any(m["empty_utterances"] == m["clips"] for m in latest["validation"]["groups"].values()):
    issues.append("A Dev group produced only empty transcripts.")
if review["stage_complete"] and not review["best_retention"]["within_proposed_margins"]:
    issues.append("No selected checkpoint satisfies both English retention margins.")
if review["stage_complete"] and review["identity"]["stage"] != "S1":
    start = review["step_zero"]["groups"]
    best = review["best_validation"]["groups"]
    if sum(best[g]["wer"] for g in groups[:2]) >= sum(start[g]["wer"] for g in groups[:2]):
        issues.append("Mean Persian WER did not improve over the previous stage parent.")
if issues:
    print("Review needed | " + " ".join(issues))
    files = ["stage1-review.json", "stage1-pcm-read.json", "stage1-plan-review.json"]
    print("Share these aggregate reports only:", ", ".join(name for name in files if (ROOT / name).is_file()))
'''

def main():
    path = ROOT / "notebooks/44_surt_cft_stage1_kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cells = []

    def add(kind, source):
        cells.append(cell(kind, source, len(cells)))

    add("markdown", """# Notebook 44 — SURT bilingual continual fine-tuning

    Use a private Kaggle GPU session with Internet enabled. Attach the original outputs of Notebooks 37–43, including the verified Notebook 43 initialization and Notebook 42 tokenizer, plus `victorling/librispeech-clean`. Attach all Notebook 45 outputs for this stage. For S2 onward add the completed previous stage output from Notebook 44, including its selected checkpoint, progress and review. For a fresh session resuming the same stage, also attach its latest output and set RESUME_STAGE1=True.

    The selected previous-stage checkpoint supplies the recognizer, optimizer, scheduler and RNG. The fixed 256-clip Dev panels guide selection. Test stays reserved. Keep all outputs private.
    """)
    add("markdown", "## 1. Settings\n\nMatch STAGE, MIX_PCT and both hour budgets to Notebook 45. S7 uses 470 hours in 47 blocks, with 10% English clean, 10% English noisy, 40% Persian clean and 40% Persian noisy. Attach the complete S6 output and start a fresh RUN_ID. Review the first 15 blocks before continuing. For a same-session continuation, change only BLOCKS_THIS_RUN in a separate cell.")
    add("code", SETTINGS)
    add("markdown", "## 2. Prepare the isolated pinned audio environment\n\nThe embedded source and dependency versions reproduce the Notebook 41 audio and augmentation pipeline. The CPU audio environment is independent of the pinned GPU model environment.")
    setup = SETUP.replace('ROOT = Path("/kaggle/working/cft-data") / (GROUP + "-" + GIGASPEECH_SUBSET if GROUP == "gigaspeech" else GROUP)',
                          'ROOT = Path("/kaggle/working/cft-data/stage1") / RUN_ID')
    setup = setup.replace('Path("/tmp/cft-dataset-runtime") / ROOT.name', 'Path("/tmp/cft-dataset-runtime") / "stage1-audio"')
    setup = setup.replace('(ROOT / "cft-plan.json").exists() or (ROOT / "shards").exists() or any(ROOT.glob("catalog-*"))',
                          '(ROOT / "plan").exists() or (ROOT / "stage1-progress.json").exists() or (ROOT / "parents").exists()')
    add("code", embedded_source(SOURCES) + setup)
    add("markdown", "## 3. Verify inputs and restore the stage plan\n\nCheck the fixed Dev inputs, bilingual tokenizer and original baseline. Match the CPU plan by stage, duration mix, budget and hashes. For a new stage, verify the completed previous stage and copy its selected training state. For a resume, restore the latest state of the current stage.")
    add("code", PREPARE)
    add("markdown", "## 4. Set up pinned Icefall GPU training runtime\n\nInstall the pinned PyTorch, k2, kaldifeat and related libraries and verify the exact Icefall checkout. Check GPU 0 individually and try GPU 1 only if the first card reports an infoROM fault. Pin the selected GPU by UUID and verify a synchronized CUDA forward and backward pass in the training environment. Continue after CUDA preflight passed and Exit 0. If no usable GPU is available, start a fresh GPU session.")
    native_setup = GPU_SETUP.split('# Obtain only the official checkpoint', 1)[0] + '\nprint("Pinned GPU runtime and Icefall checkout ready for CFT", flush=True)'
    native_setup = native_setup.replace('run_logged(["nvidia-smi"], "gpu-device", GPU_ENV)', GPU_CHECK)
    add("code", native_setup)
    add("markdown", "## 5. Train or resume the current stage\n\nThe runner reproduces the parent or latest Dev results. With USE_PCM_CACHE=True it lists missing blocks, uses the verified mounted audio where available and renders missing blocks from the original Train inputs as they are reached. Keep all original inputs attached. Invalid hashes or inconsistent receipts stop the run. Only one block occupies temporary PCM storage at a time. To continue in the same session, change BLOCKS_THIS_RUN in a separate cell and rerun section 5.")
    add("code", RUNNER)
    add("markdown", "## 6. Evaluate latest and selected checkpoints and save reports\n\nRun the full SURT bridge evaluation for the latest and selected recognizer weights. Save the aggregate stage report and model-only transfer export. In cached mode stage1-pcm-read.json lists mounted transfers under blocks and locally generated PCM under rendered_in_session. The full bridge is a transfer diagnostic. Test remains unused. If the run stopped at a durable block, this section can still report all committed work.")
    add("code", '''execute_stage1("report")
from IPython.display import FileLink, display
names = ["stage1-plan-review.json", "stage1-progress.json", "stage1-review.json", "stage1-selected-single.pt"]
if USE_PCM_CACHE and (ROOT / "stage1-pcm-read.json").is_file():
    names.append("stage1-pcm-read.json")
    timings = json.loads((ROOT / "stage1-pcm-read.json").read_text())
    print("Locally rendered blocks:", [b["block"] for b in timings.get("rendered_in_session", [])])
for name in names:
    path = ROOT / name
    print(f"{name} | {path.stat().st_size:,} bytes", flush=True)
    display(FileLink(str(path)))

''' + REVIEW)
    add("markdown", "## 7. Save or continue\n\nSave Version with Files privately after section 6. Keep the plan, selected and latest checkpoints, progress, review and tokenizer. Review the completed stage before switching to the next mix. For a new stage use RESUME_STAGE1=False and a new RUN_ID. For a fresh session resuming the same stage use RESUME_STAGE1=True and attach its saved output.")
    notebook.update(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python"}, "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}})
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (ROOT / "outputs/44_cft_stage_review_cell.txt").write_text(REVIEW, encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
