"""Generate private standalone Notebook 44 for bounded, resumable Stage 1 CFT."""

import json
from make_notebooks import ROOT, SETUP, cell, embedded_source
from make_baseline_notebook import SOURCES as BASE_SOURCES, GPU_SETUP

SOURCES = {**BASE_SOURCES, "stage1_pcm.py": ROOT / "scripts/surt_cft/stage1_pcm.py", "stage1.json": ROOT / "configs/surt_cft/stage1.json",
           "stage1_data.py": ROOT / "scripts/surt_cft/stage1_data.py",
           "stage1_train.py": ROOT / "scripts/surt_cft/stage1_train.py"}

SETTINGS = '''from pathlib import Path
import os
import re
import uuid
os.umask(0o077)
RUN_ID = globals().get("RUN_ID", "stage1-" + uuid.uuid4().hex[:12])
if not re.fullmatch(r"[a-z0-9][a-z0-9-]{5,63}", RUN_ID):
    raise ValueError("Choose a unique, path-safe RUN_ID")
INPUT_ROOT = Path("/kaggle/input")
STAGE_HOURS = 500.0  # Total audio exposure planned for Stage 1; freeze before training.
BLOCK_HOURS = 10.0   # Audio hours per durable block; freeze before training.
BLOCKS_THIS_RUN = 1  # First run: one genuine training block. Increase after reviewing it.
SESSION_HOURS = 18.0 # Maximum wall-clock time per invocation, checked at block boundaries.
RESUME_STAGE1 = False  # True only when attaching the previous Notebook 44 output in a fresh session.
USE_PCM_CACHE = False  # Set True for the mounted Notebook 45 cache.
PCM_REPORT_OVERRIDE = ""  # Optional exact path to pcm-cache-review.json.
RESUME_REPORT_OVERRIDE = "" # Exact stage1-progress.json if mounted predecessor is ambiguous.
INIT_REVIEW_OVERRIDE = ""   # Exact reviewed stage1-init-review.json if needed.
TRAIN_MANIFEST_OVERRIDE = ""
FREEZE_REPORT_OVERRIDE = ""
TOKENIZER_OVERRIDE = ""  # Optional exact path to the Notebook 42 bilingual-surt-tokenizer.zip.
LIBRI_OVERRIDE = ""
print(f"Run {RUN_ID} | planned {STAGE_HOURS} audio hours | blocks {BLOCK_HOURS} h | this invocation {BLOCKS_THIS_RUN} blocks", flush=True)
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
        directories[:] = [d for d in directories if d not in ("shards", "cv27-shards", "LibriSpeech", "clips", "source", "logs", "PRIVATE-blocks", "review-batches", "train-clean-100", "train-clean-360", "dev-clean", "test-clean")]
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
           "--stage-hours", str(STAGE_HOURS), "--block-hours", str(BLOCK_HOURS),
           "--init-override", INIT_REVIEW_OVERRIDE, "--train-override", TRAIN_MANIFEST_OVERRIDE,
           "--resume-override", RESUME_REPORT_OVERRIDE, "--libri-override", LIBRI_OVERRIDE]
if RESUME_STAGE1:
    command.append("--resume")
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
    plan = json.loads((ROOT / "plan/stage1-plan.json").read_text())
    if plan["stage_hours"] != STAGE_HOURS or plan["block_hours"] != BLOCK_HOURS:
        raise ValueError("Stage budget differs from frozen plan; restore the original settings or make a fresh run")
    if USE_PCM_CACHE:
        if not (ROOT / "stage1-progress.json").is_file():
            raise RuntimeError("Restore the prior Notebook 44 run in section 3 before using a PCM cache.")
        cache_action = "stage" if action == "train" else "summarize"
        run_logged([str(PYTHON), "-u", str(SOURCE_DIR / "stage1_pcm.py"), "--action", cache_action,
                    "--root", str(ROOT), "--inputs", str(INPUT_ROOT), "--source", str(SOURCE_DIR),
                    "--cache", str(TRAIN_CACHE), "--plan-id", plan["plan_id"], "--override", PCM_REPORT_OVERRIDE,
                    "--count", str(BLOCKS_THIS_RUN)], f"pcm-{cache_action}", ENV)
    run_logged([str(GPU_PYTHON), "-u", str(SOURCE_DIR / "stage1_train.py"), "--action", action,
                "--root", str(ROOT), "--inputs", str(INPUT_ROOT), "--source", str(SOURCE_DIR), "--icefall", str(ICE),
                "--cache", str(TRAIN_CACHE), "--dev-cache", str(DEV_CACHE), "--audio-python", str(PYTHON),
                "--audio-ld-library-path", ENV.get("LD_LIBRARY_PATH", ""),
                "--blocks-this-run", str(BLOCKS_THIS_RUN), "--session-hours", str(SESSION_HOURS)], action, GPU_ENV)

execute_stage1("train")'''


def main():
    path = ROOT / "notebooks/44_surt_cft_stage1_kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cells = []

    def add(kind, source):
        cells.append(cell(kind, source, len(cells)))

    add("markdown", """# Notebook 44 — SURT CFT Stage 1: English replay and Persian learning

    Train the 973-ID single-speaker recognizer initialized from the official English pre-mixture Zipformer and verified in Notebook 43. The official full SURT is retained through the verified bridge checkpoint for separate evaluation. The Stage 1 parent has zero training updates; this notebook starts actual CFT. The default 500-hour plan contains approximately 200 hours EN-clean, 100 hours EN-noisy natural, 100 hours EN-noisy synthetic and 100 hours FA-clean; no FA-noisy Train clips are scheduled in S1. Audio duration determines all shares. Each base recording and exact base PCM hash appears at most once in the stage. Training is performed over fixed 10-hour blocks. The first run defaults to one genuine block so that learning, English retention, GPU memory and throughput can be reviewed; subsequent calls can advance the same plan to its end.

    **Fresh private Kaggle GPU session, Internet enabled.** Attach the completed Notebook 43 output saved as `CFT-Stage1-Ready` (contains the verified Stage 1 initialization weights, report and tokenizer artifact), the final private outputs of Notebooks 37–41, **Notebook 42 with `bilingual-surt-tokenizer.zip`**, and the original `victorling/librispeech-clean` dataset. Attach all parts if saved separately. No CV27 archive or corpus/model weight redownload is needed. On a later fresh session also attach the saved Notebook 44 output and set `RESUME_STAGE1=True`. For blocks 4 and 5, attach Notebook 45 and set `USE_PCM_CACHE=True` and `BLOCKS_THIS_RUN=2` after block 3. Sources and configuration are embedded. No project SHA or API secret is needed.

    The four fixed Dev panels (256 clips) are used throughout; Test is untouched. Updated model, optimizer and scheduler state, RNG and plan cursor are checkpointed at block boundaries. Full SURT bridge scores are a separate transfer diagnostic until the mixture-training phase. Keep all output private.
    """)
    add("markdown", "## 1. Settings\n\nKeep STAGE_HOURS and BLOCK_HOURS unchanged after freezing the plan. Retain RUN_ID during same-session continuation. Increase BLOCKS_THIS_RUN to continue training in the same session. For a fresh resumed session use a new RUN_ID and set RESUME_STAGE1 to True. If multiple mounted predecessors have ambiguous progress, provide the exact progress report path.")
    add("code", SETTINGS)
    add("markdown", "## 2. Prepare the isolated pinned audio environment\n\nThe embedded source and dependency versions reproduce the Notebook 41 audio and augmentation pipeline. The CPU audio environment is independent of the pinned GPU model environment.")
    setup = SETUP.replace('ROOT = Path("/kaggle/working/cft-data") / (GROUP + "-" + GIGASPEECH_SUBSET if GROUP == "gigaspeech" else GROUP)',
                          'ROOT = Path("/kaggle/working/cft-data/stage1") / RUN_ID')
    setup = setup.replace('Path("/tmp/cft-dataset-runtime") / ROOT.name', 'Path("/tmp/cft-dataset-runtime") / "stage1-audio"')
    setup = setup.replace('(ROOT / "cft-plan.json").exists() or (ROOT / "shards").exists() or any(ROOT.glob("catalog-*"))',
                          '(ROOT / "plan").exists() or (ROOT / "stage1-progress.json").exists() or (ROOT / "parents").exists()')
    add("code", embedded_source(SOURCES) + setup)
    add("markdown", "## 3. Verify inputs and freeze or restore the stage plan\n\nVerify the exact Notebook 43 initialization report and both parent checkpoint digests, the Notebook 41 Dev/Train split and the Notebook 42 bilingual tokenizer. If tokenizer discovery fails, add the final Notebook 42 output and rerun section 3 with the same RUN_ID. Scan the frozen Train metadata once and select duration-balanced source/speaker rounds, with globally unique base recording and exact waveform hashes. EN-noisy is divided equally between natural GigaSpeech and deterministic noisy LibriSpeech replay. Write private block manifests and a small plan report. Fresh continuation verifies and restores the original plan and the latest/best checkpoints; only the required audio is rendered later. The complete Test split remains reserved.")
    add("code", PREPARE)
    add("markdown", "## 4. Set up pinned Icefall GPU training runtime\n\nInstall the pinned PyTorch, k2, kaldifeat and related libraries and verify the exact Icefall checkout. Check GPU 0 individually and try GPU 1 only if the first card reports an infoROM fault. Pin the selected GPU by UUID and verify a synchronized CUDA forward and backward pass in the training environment. Continue after CUDA preflight passed and Exit 0. If no usable GPU is available, start a fresh GPU session.")
    native_setup = GPU_SETUP.split('# Obtain only the official checkpoint', 1)[0] + '\nprint("Pinned GPU runtime and Icefall checkout ready for Stage 1", flush=True)'
    native_setup = native_setup.replace('run_logged(["nvidia-smi"], "gpu-device", GPU_ENV)', GPU_CHECK)
    add("code", native_setup)
    add("markdown", "## 5. Train or resume Stage 1\n\nReproduce the corrected zero-update Baseline before training or the latest durable validation evidence before resume. With USE_PCM_CACHE=True the next requested blocks are copied from Notebook 45 into temporary storage and checked before training. Otherwise the original renderer prepares each block. Training uses the frozen bilingual tokenizer, native pruned RNN-T/simple loss with a warmup, conservative ScaledAdam rates for encoder and heads, Eden and light training-only SpecAugment. Use duration- and padding-bounded batches. Log real parameter updates, finite losses and gradients, actual audio exposure, validation WER/CER, checkpoint selection and English retention against S0. The temporary PCM cache holds the requested blocks in mounted mode and one block in the original mode. Completed blocks are saved atomically with model, optimizer, scheduler and RNG states. Previous best/latest weights and immutable block receipts are retained; obsolete rolling local copies are retired after a durable commit. The first 10-hour block counts toward the 500-hour Stage 1, and is not a separate pilot dataset. To continue in this session, change BLOCKS_THIS_RUN in section 1 and rerun this section. No training restarts from step zero on a valid resume.")
    add("code", RUNNER)
    add("markdown", "## 6. Evaluate latest and selected checkpoints and save reports\n\nRun the full SURT bridge evaluation for the latest and selected recognizer weights, keep the full official A0 result as the reference and measure the four fixed Dev panels. Save the aggregate stage report and model-only transfer export. In cached mode stage1-pcm-read.json reports transfer time, local verification and training time separately. The full bridge is a transfer diagnostic; full-model mixture training is a later phase. Test remains unused. If the run was stopped at a durable block, this section can still report all committed work.")
    add("code", '''execute_stage1("report")
from IPython.display import FileLink, display
names = ["stage1-plan-review.json", "stage1-progress.json", "stage1-review.json", "stage1-selected-single.pt"]
if USE_PCM_CACHE:
    names.append("stage1-pcm-read.json")
for name in names:
    path = ROOT / name
    print(f"{name} | {path.stat().st_size:,} bytes", flush=True)
    display(FileLink(str(path)))''')
    add("markdown", "## 7. Save or continue\n\nSave Version with Files privately after section 6. Keep the plan directory, checkpoint directory containing latest and best, stage1-progress.json, stage1-review.json and tokenizer. The temporary training PCM cache is rebuilt from the mounted source files; it is not required in the next session. To resume in a fresh session attach that output in addition to the original inputs (Notebooks 37–43 including the Notebook 42 tokenizer, plus LibriSpeech), set RESUME_STAGE1=True, retain the exact plan settings, and run in order. Disable USE_PCM_CACHE for a later block without a prepared cache. When all planned blocks have completed, review the actual duration ratios, WER/CER, English retention and bridge behavior before Stage 2. Estimated runtime for the first 10 hours of audio is about 15–45 minutes after environment and plan setup; full 500-hour training may take about 10–20 or more GPU hours depending on cache/mount throughput. Actual speed and memory are logged for each block; use these measurements to plan later sessions.")
    notebook.update(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python"}, "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}})
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
