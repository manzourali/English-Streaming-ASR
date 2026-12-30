"""Generate the private paired Persian Dev evaluation notebook."""

import hashlib
import json

from make_baseline_notebook import GPU_SETUP, SOURCES as BASE_SOURCES
from make_notebooks import ROOT, SETUP, cell, embedded_source
from make_quality_notebook import SOURCES as QUALITY_SOURCES
from make_stage1_notebook import GPU_CHECK


SOURCES = {
    **BASE_SOURCES,
    **{name: QUALITY_SOURCES[name] for name in (
        "prepare_data.py", "assemble_data.py", "quality_freeze.py", "quality_freeze.json")},
    "stage1_data.py": ROOT / "scripts/surt_cft/stage1_data.py",
    "persian_dev.py": ROOT / "scripts/surt_cft/persian_dev.py",
    "persian_dev.json": ROOT / "configs/surt_cft/persian_dev.json",
}

SETTINGS = '''import json
import os
from pathlib import Path
import re
import uuid

os.umask(0o077)
INPUT_ROOT = Path("/kaggle/input")
COMPARISON = "S5-S6"  # Historical comparisons: "S4-S5" or "S2-S4".
RUN_ID = globals().get("RUN_ID", "fa-dev-" + uuid.uuid4().hex[:12])
if not re.fullmatch(r"[a-z0-9][a-z0-9-]{5,63}", RUN_ID):
    raise ValueError("Choose a unique, path-safe run ID.")
TOKENIZER_OVERRIDE = ""  # Optional exact path to the Notebook 42 ZIP or extracted folder.
print("Persian Dev run:", RUN_ID, flush=True)
'''

PREPARE = '''DEV_CACHE = Path("/tmp/cft-persian-dev") / RUN_ID
command = ["-u", str(SOURCE_DIR / "persian_dev.py"), "--root", str(ROOT),
           "--source", str(SOURCE_DIR), "--inputs", str(INPUT_ROOT), "--cache", str(DEV_CACHE),
           "--comparison", COMPARISON]
run_logged([str(PYTHON), *command, "--action", "prepare", "--tokenizer-override", TOKENIZER_OVERRIDE],
           "prepare-persian-dev", ENV)
'''

RESULTS = '''from IPython.display import FileLink, display

report = json.loads((ROOT / "persian-dev-review.json").read_text())
print("Panel:", report["panel"]["panel_id"])
print("Group | Stage | WER | CER | Word errors / words | Character errors / characters")
for group in ("FA-clean", "FA-noisy"):
    for stage in sorted(report["models"]):
        m = report["models"][stage]["groups"][group]
        print(f"{group} | {stage} | {m['wer']:.2%} | {m['cer']:.2%} | "
              f"{m['word_errors']:,}/{m['reference_words']:,} | "
              f"{m['character_errors']:,}/{m['reference_characters']:,}")
    for pair in (key for key in report if "_minus_" in key):
        delta = report[pair][group]
        for metric in ("wer", "cer"):
            low, high = delta[metric + "_95ci_pp"]
            print(f"  {pair.replace('_', ' ')} {metric.upper()} {delta['delta_' + metric + '_pp']:+.2f} pp "
                  f"| 95% interval [{low:+.2f}, {high:+.2f}] pp")
for name in ("panel-review.json", "persian-dev-review.json"):
    display(FileLink(str(ROOT / name)))
'''


def psrb_cells():
    # Keep the optional evaluation usable after section 6 of an already running notebook.
    script = (ROOT / "scripts/surt_cft/psrb.py").read_text(encoding="utf-8")
    digest = hashlib.sha256(script.encode()).hexdigest()
    prepare = f'''import hashlib

RUN_PSRB = False  # Set True to download the public sample and evaluate selected S4.
if RUN_PSRB:
    if not (ROOT / "persian-dev-review.json").is_file():
        raise RuntimeError("Finish the Persian Dev comparison first.")
    PSRB_OUTPUT = ROOT / "psrb"
    PSRB_CACHE = Path("/tmp/cft-psrb") / RUN_ID
    script = {script!r}
    path = SOURCE_DIR / "psrb_v2.py"
    if hashlib.sha256(script.encode()).hexdigest() != "{digest}":
        raise RuntimeError("Embedded PSRB script changed.")
    if path.exists() and path.read_text() != script:
        raise RuntimeError("Different PSRB source in this run. Preserve it and use a fresh run ID.")
    if not path.exists():
        path.write_text(script, encoding="utf-8")
    psrb_command = ["-u", str(path), "--root", str(ROOT), "--source", str(SOURCE_DIR),
                    "--inputs", str(INPUT_ROOT), "--cache", str(PSRB_CACHE),
                    "--output", str(PSRB_OUTPUT), "--icefall", str(ICE)]
    run_logged([str(PYTHON), *psrb_command, "--action", "prepare"], "prepare-psrb", ENV)
else:
    print("PSRB skipped. Set RUN_PSRB = True to run sections 7 and 8.")
'''
    evaluate = '''if RUN_PSRB:
    from IPython.display import FileLink, display

    run_logged([str(GPU_PYTHON), *psrb_command, "--action", "evaluate"], "evaluate-psrb", GPU_ENV)
    review_path = PSRB_OUTPUT / "psrb-review.json"
    psrb_review = json.loads(review_path.read_text())
    inventory = psrb_review["inputs"]
    print(f"Files: {inventory['source_clips']} | unique audio: {inventory['unique_waveforms']} | "
          f"scored: {inventory['clips']} | excluded: {inventory['excluded_clips']}")
    print("S4 | selected block 28 | PSRB | single-speaker is the primary result")
    print("Group | Clips | WER | CER | Word errors / words | Character errors / characters")
    for group in ("single", "multiple", "all"):
        m = psrb_review["groups"][group]
        print(f"{group} | {m['clips']} | {m['wer']:.2%} | {m['cer']:.2%} | "
              f"{m['word_errors']:,}/{m['reference_words']:,} | "
              f"{m['character_errors']:,}/{m['reference_characters']:,}")
    m = psrb_review["single_without_diacritics_and_punctuation"]
    print(f"Single, without diacritics and punctuation | WER {m['wer']:.2%} | CER {m['cer']:.2%}")
    display(FileLink(str(review_path)))
'''
    return prepare, evaluate


def main():
    path = ROOT / "notebooks/46_surt_cft_persian_dev_kaggle.ipynb"
    cells = []

    def add(kind, source):
        cells.append(cell(kind, source, len(cells)))

    add("markdown", """# Notebook 46 — Paired Persian Dev evaluation

    Start a private Kaggle GPU session with Internet enabled for pinned dependencies and Icefall. Attach the complete private outputs of:

    - Notebook 37 with Neyshekar and MUSAN (both parts if separate).
    - Notebook 40 with the corrected assembly catalogue and all CV27 shards.
    - Notebook 41 with the original freeze, Train manifest and listening decisions.
    - Notebook 42 with the bilingual tokenizer.
    - Notebook 44 for completed S5 and S6, each with its review and selected single-speaker export. For historical comparisons, attach the corresponding stages. The optional PSRB evaluation also requires S4.

    No training is performed. The evaluation uses Dev only. Keep the original 256-clip panel for training decisions and reserve Test for final evaluation. Keep all outputs private.
    """)
    add("markdown", "## 1. Settings\n\nUse the defaults for S5 versus S6. Start with a new run ID. The selected exports are pinned by SHA-256.")
    add("code", SETTINGS)
    add("markdown", "## 2. Prepare the isolated audio runtime\n\nThe embedded sources reproduce the frozen data pipeline.")
    setup = SETUP.replace('ROOT = Path("/kaggle/working/cft-data") / (GROUP + "-" + GIGASPEECH_SUBSET if GROUP == "gigaspeech" else GROUP)',
                          'ROOT = Path("/kaggle/working/cft-data/persian-dev") / RUN_ID')
    setup = setup.replace('(ROOT / "cft-plan.json").exists() or (ROOT / "shards").exists() or any(ROOT.glob("catalog-*"))',
                          '(ROOT / "PRIVATE-persian-dev.jsonl").exists() or (ROOT / "panel-review.json").exists()')
    add("code", embedded_source(SOURCES) + setup)
    add("markdown", """## 3. Freeze 2,048 additional Persian Dev clips

    Verify the candidate catalogue from Notebook 40 and the signed split freeze from Notebook 41. Exclude the original Dev clips, duplicate recordings and rejected listening samples. Select 1,024 high-contrast CV27 clips and 1,024 Neyshekar clips with their frozen MUSAN Dev noise assignments. Sample in speaker or source rounds, balancing seen and unseen CV27 prompts when possible. The new clips receive automatic checks only.

    The private manifest fixes the order, reference and waveform hashes. Temporary PCM lives under /tmp. Rerun this section in the same session if preparation was interrupted.
    """)
    add("code", PREPARE)
    add("markdown", "## 4. Prepare the pinned GPU environment\n\nVerify the Icefall revision and CUDA device. Continue after the CUDA preflight passes.")
    setup = GPU_SETUP.split("# Obtain only the official checkpoint", 1)[0]
    add("code", setup.replace('run_logged(["nvidia-smi"], "gpu-device", GPU_ENV)', GPU_CHECK))
    add("markdown", """## 5. Decode the selected checkpoints

    Use the same input features, bilingual tokenizer, single-speaker recognizer, greedy search and normalized Persian scorer as Notebook 44. The default compares S6 block 37 with S5 block 48 on the original 2,048-clip panel. Negative differences favor the later stage. The paired 95% intervals resample speakers or sources, preserving the pairing.
    """)
    add("code", '''run_logged([str(GPU_PYTHON), *command, "--action", "evaluate", "--icefall", str(ICE)],
           "compare-persian-dev", GPU_ENV)
''')
    add("markdown", """## 6. Review and save

    Save Version with Files privately. Keep the frozen manifest and per-clip outputs for reproducibility. Share only panel-review.json and persian-dev-review.json. A confidence interval spanning zero leaves the direction uncertain on this panel.
    """)
    add("code", RESULTS)
    prepare, evaluate = psrb_cells()
    add("markdown", """## 7. Optional external evaluation on PSRB

    Set RUN_PSRB = True to fetch or reuse the public [PartAI/PSRB](https://huggingface.co/datasets/PartAI/PSRB) one-hour research sample at a fixed revision. This uses the existing CPU runtime and temporary storage under /tmp. Check all 344 WAVs, transcript alignment, speaker counts and exact PCM overlap with Train and Dev. For identical waveforms, keep the first numeric ID if the normalized reference and speaker count agree. Exclude the whole group if either conflicts. Keep the results separate from the CFT panels.
    """)
    add("code", prepare)
    add("markdown", """## 8. Evaluate selected S4 on PSRB

    Use the same single-speaker recognizer, greedy search and Persian scoring as section 5. Use single-speaker clips for the primary result. Multiple-speaker and all-clip scores are diagnostic only. The optional secondary score removes diacritics and punctuation from both sides. Share only psrb-review.json. Keep private transcripts in the private output.
    """)
    add("code", evaluate)
    # A single paste lets an active session use the new sections without restarting.
    standalone = ROOT / "outputs/46_cv27_psrb_s4_cell.txt"
    standalone.parent.mkdir(exist_ok=True)
    standalone.write_text(prepare.replace("RUN_PSRB = False", "RUN_PSRB = True") + "\n" + evaluate, encoding="utf-8")
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"},
                             "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}}}
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
