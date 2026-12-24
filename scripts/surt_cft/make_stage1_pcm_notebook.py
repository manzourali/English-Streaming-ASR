"""Generate the private CPU-only PCM preparation notebook for Stage 1."""

import json
from make_notebooks import ROOT, SETUP, cell, embedded_source
from make_stage1_notebook import SOURCES as STAGE_SOURCES

SOURCES = {name: STAGE_SOURCES[name] for name in (
    "stage1_pcm.py", "stage1_data.py", "baseline_data.py", "cft_audio.py", "cft_assembly_audio.py",
    "cft_mounted_audio.py", "stage1.json", "baseline.json", "dataset_preparation.json", "requirements-data.txt")}

SETTINGS = '''from pathlib import Path
import os
import re
import uuid
os.umask(0o077)
RUN_ID = globals().get("RUN_ID", "pcm-" + uuid.uuid4().hex[:12])
if not re.fullmatch(r"[a-z0-9][a-z0-9-]{5,63}", RUN_ID):
    raise ValueError("Choose a unique, path-safe RUN_ID")
INPUT_ROOT = Path("/kaggle/input")
PLAN_ID = "688203a093f724c1b81d5a5b2c6489b8ac26e8266c8661d09e09a5748f1ca1f2"
BLOCKS = [4, 5]
PLAN_OVERRIDE = ""  # Optional exact path to the saved Notebook 44 plan/stage1-plan.json.
LIBRI_OVERRIDE = ""  # Optional original LibriSpeech mount.
print(f"Run {RUN_ID} | Stage 1 | blocks {BLOCKS}", flush=True)
'''

BUILD = '''run_logged([str(PYTHON), "-u", str(SOURCE_DIR / "stage1_pcm.py"), "--action", "build",
            "--root", str(ROOT), "--inputs", str(INPUT_ROOT), "--source", str(SOURCE_DIR),
            "--cache", str(ROOT / "pcm"), "--plan-id", PLAN_ID, "--override", PLAN_OVERRIDE,
            "--libri-override", LIBRI_OVERRIDE, "--blocks", *map(str, BLOCKS)], "render-pcm", ENV)
'''

SHOW = '''from IPython.display import FileLink, display
report_path = ROOT / "pcm-cache-review.json"
review = json.loads(report_path.read_text())
if review["plan_id"] != PLAN_ID or [b["block"] for b in review["blocks"]] != BLOCKS:
    raise RuntimeError("The completed cache does not match the requested plan and blocks.")
for b in review["blocks"]:
    print(f"Block {b['block']} | {b['clips']:,} clips | {b['hours']:.3f} h | "
          f"{b['bytes']/1e9:.2f} GB | CPU render {b['cpu_render_seconds']:.1f} s")
print(f"Total {review['total_bytes']/1e9:.2f} GB | elapsed {review['elapsed_seconds']:.1f} s")
display(FileLink(str(report_path)))
'''


def main():
    path = ROOT / "notebooks/45_surt_cft_stage1_pcm_kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cells = []

    def add(kind, text):
        cells.append(cell(kind, text, len(cells)))

    add("markdown", """# Notebook 45 — CPU preparation of Stage 1 PCM blocks 4 and 5

    **Private Kaggle session, Accelerator None, Internet on for the pinned Python environment.** Attach the saved Notebook 44 output containing the original `plan/` directory, the final outputs of Notebooks 37 (MUSAN), 39 (GigaSpeech), 40 (corrected CV27), 41 (frozen noise manifest), and the original `victorling/librispeech-clean` dataset. Attach all required parts. The plan is sufficient even if only block 1 has finished. No model, tokenizer, GPU or API secret is required.

    Prepare the exact planned 16 kHz mono PCM16 samples with the same renderer as Notebook 44, including the fixed MUSAN mixes. Only Train blocks 4 and 5 are rendered. Allow about 2.3 GB of PCM plus temporary space and the 2 GiB reserve. No corpus download or training is performed.
    """)
    add("markdown", "## 1. Settings\n\nKeep the pinned plan ID and block list for this run. Keep RUN_ID when retrying in the same session. Use a fresh RUN_ID for a different block set.")
    add("code", SETTINGS)
    add("markdown", "## 2. Set up the CPU audio environment\n\nCheck the embedded source hashes and install the pinned audio dependencies. Logs are written to the private output directory.")
    setup = SETUP.replace('ROOT = Path("/kaggle/working/cft-data") / (GROUP + "-" + GIGASPEECH_SUBSET if GROUP == "gigaspeech" else GROUP)',
                          'ROOT = Path("/kaggle/working/cft-data/stage1-pcm") / RUN_ID')
    setup = setup.replace('(ROOT / "cft-plan.json").exists() or (ROOT / "shards").exists() or any(ROOT.glob("catalog-*"))',
                          '(ROOT / "pcm").exists() or (ROOT / "pcm-cache-review.json").exists()')
    add("code", embedded_source(SOURCES) + setup)
    add("markdown", "## 3. Render and verify the two blocks\n\nCheck the original plan, manifests, source shards and noise assignments. Render the scheduled clips and verify every index entry, duration and PCM digest. Progress is printed every 256 clips. A retry in the same session reuses completed verified blocks.")
    add("code", BUILD)
    add("markdown", "## 4. Review and save\n\nKeep the report and both block directories together. Save Version with Files privately as `CFT-S1-PCM-B04-B05`. Share only the aggregate JSON.")
    add("code", SHOW)
    add("markdown", """## 5. Continue training in Notebook 44

    In a new GPU session, attach the original Notebook 44 inputs, the saved Notebook 44 output **after block 3**, and this Notebook 45 output. Use the updated Notebook 44. Set `RESUME_STAGE1=True`, `USE_PCM_CACHE=True`, `BLOCKS_THIS_RUN=2`, `STAGE_HOURS=500.0`, and `BLOCK_HOURS=10.0`. Run sections 1–6. Section 3 should report three restored blocks. Section 5 stages and verifies the mounted PCM and restores the latest optimizer, scheduler and RNG. Section 6 reports the measured cache read time in `stage1-pcm-read.json` alongside `stage1-review.json`. If block 4 has already been committed, use `BLOCKS_THIS_RUN=1` for block 5.
    """)
    notebook.update(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python"}, "kaggle": {"accelerator": "none", "isInternetEnabled": True}})
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
