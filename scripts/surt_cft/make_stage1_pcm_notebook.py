"""Generate the private CPU-only PCM preparation notebook for CFT stages."""

import json
from make_notebooks import ROOT, SETUP, cell, embedded_source
from make_stage1_notebook import SOURCES as STAGE_SOURCES, STAGE_SETTINGS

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
''' + STAGE_SETTINGS + '''BLOCKS = list(range(1, 19))  # Other sessions use range(19, 35) and range(35, 48).
if not re.fullmatch(r"S[1-7]", STAGE):
    raise ValueError("Choose a stage from S1 through S7.")
COMPRESS = True  # Stream lossless FLAC to disk and verify the decoded PCM.
TRAIN_MANIFEST_OVERRIDE = ""
LIBRI_OVERRIDE = ""  # Optional original LibriSpeech mount.
print(f"Run {RUN_ID} | {STAGE} | blocks {BLOCKS} | lossless FLAC: {COMPRESS}", flush=True)
'''

BUILD = '''if not 1 <= len(BLOCKS) <= 18 or len(set(BLOCKS)) != len(BLOCKS):
    raise ValueError("Select one to eighteen distinct blocks for this session.")
if any(type(n) is not int or n < 1 for n in BLOCKS):
    raise ValueError("Use positive integer block numbers.")

settings = ["--stage", STAGE, "--mix", json.dumps(MIX_PCT),
            "--stage-hours", str(STAGE_HOURS), "--block-hours", str(BLOCK_HOURS)]
run_logged([str(PYTHON), "-u", str(SOURCE_DIR / "stage1_data.py"), "--action", "plan",
            "--root", str(ROOT), "--inputs", str(INPUT_ROOT), "--source", str(SOURCE_DIR),
            "--cache", str(CACHE), "--plan-override", PLAN_OVERRIDE,
            "--train-override", TRAIN_MANIFEST_OVERRIDE, *settings], "plan", ENV)
plan_path = ROOT / "plan/stage1-plan.json"
plan = json.loads(plan_path.read_text())
if max(BLOCKS) > len(plan["blocks"]):
    raise ValueError("Block outside this stage plan.")
command = [str(PYTHON), "-u", str(SOURCE_DIR / "stage1_pcm.py"), "--action", "build",
           "--root", str(ROOT), "--inputs", str(INPUT_ROOT), "--source", str(SOURCE_DIR),
           "--cache", str(ROOT / "pcm"), "--plan-id", plan["plan_id"], "--override", str(plan_path),
           "--libri-override", LIBRI_OVERRIDE, *settings, "--blocks", *map(str, BLOCKS)]
if COMPRESS:
    command.append("--compress")
run_logged(command, "render-pcm", ENV)
'''

SHOW = '''from IPython.display import FileLink, display
report_path = ROOT / "pcm-cache-review.json"
review = json.loads(report_path.read_text())
if review["plan_id"] != plan["plan_id"] or [b["block"] for b in review["blocks"]] != BLOCKS:
    raise RuntimeError("The completed cache does not match the requested plan and blocks.")
for b in review["blocks"]:
    print(f"Block {b['block']} | {b['clips']:,} clips | {b['hours']:.3f} h | "
          f"{b['stored_bytes']/2**30:.2f} GiB | CPU render {b['cpu_render_seconds']:.1f} s")
print(f"{STAGE} | plan {review['plan_id']} | verified blocks {BLOCKS}")
if "fa_noisy_supplement" in plan:
    supplement = plan["fa_noisy_supplement"]
    print(f"Full stage FA-noisy | Neyshekar + MUSAN: {supplement['neyshekar_hours']:.3f} h | "
          f"CV27 + MUSAN: {supplement['hours']:.3f} h | repeated bases: {plan['repeat_presentations']}")
print(f"Stored {review['stored_bytes']/2**30:.2f} GiB | PCM {review['total_bytes']/2**30:.2f} GiB")
display(FileLink(str(report_path)))
'''


def main():
    path = ROOT / "notebooks/45_surt_cft_stage1_pcm_kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cells = []

    def add(kind, text):
        cells.append(cell(kind, text, len(cells)))

    add("markdown", """# Notebook 45 — Independent CPU cache preparation for CFT

    Use private Kaggle CPU sessions with Internet enabled for the pinned environment. Attach the final outputs of Notebooks 37 (Neyshekar and MUSAN), 39 (GigaSpeech), 40 (CV27), 41 (frozen Train and noise manifests) and `victorling/librispeech-clean`. Each session builds the same deterministic plan and renders only the requested blocks. No earlier cache or training output is required.

    For S7, run three sessions with the same 470-hour plan and ranges 1–18, 19–34 and 35–47. The default mix is 10% English clean, 10% English noisy, 40% Persian clean and 40% Persian noisy. English noisy is split equally between natural and synthetic recordings.

    The 376-hour Persian target fits the 384.02 hours of eligible Persian recordings. For 188 hours of noisy Persian, the planner uses about 91.30 hours of Neyshekar and 96.70 hours of additional CV27, both mixed with MUSAN Train noise. These CV27 recordings are distinct from the 188 hours of clean Persian. Section 4 prints the source durations for the entire stage.
    """)
    add("markdown", "## 1. Settings\n\nKeep the same STAGE, MIX_PCT, STAGE_HOURS and BLOCK_HOURS across sessions. Change BLOCKS only. Keep COMPRESS=True for lossless FLAC, especially for 18 blocks. The actual storage ratio depends on the audio. The builder protects the 2 GiB reserve and verifies the decoded PCM digest.")
    add("code", SETTINGS)
    add("markdown", "## 2. Set up the CPU audio environment\n\nCheck the embedded source hashes and install the pinned audio dependencies. Logs are written to the private output directory.")
    setup = SETUP.replace('ROOT = Path("/kaggle/working/cft-data") / (GROUP + "-" + GIGASPEECH_SUBSET if GROUP == "gigaspeech" else GROUP)',
                          'ROOT = Path("/kaggle/working/cft-data") / f"stage{STAGE[1:]}-pcm" / RUN_ID')
    setup = setup.replace('(ROOT / "cft-plan.json").exists() or (ROOT / "shards").exists() or any(ROOT.glob("catalog-*"))',
                          '(ROOT / "pcm").exists() or (ROOT / "pcm-cache-review.json").exists() or (ROOT / "plan").exists()')
    add("code", embedded_source(SOURCES) + setup)
    add("markdown", "## 3. Freeze the plan and prepare the selected audio\n\nCheck the pinned Train manifest, select duration-balanced source rounds and render only the requested blocks. On retry, keep the same RUN_ID and settings. Verified completed blocks are reused.")
    add("code", BUILD)
    add("markdown", "## 4. Review and save\n\nCheck that all three sessions print the same plan ID. Keep the plan, PCM directory and review together. Save Version with Files privately for each range, for example CFT-S7-PCM-B01-B18, CFT-S7-PCM-B19-B34 and CFT-S7-PCM-B35-B47.")
    add("code", SHOW)
    add("markdown", "## 5. Continue in Notebook 44\n\nAttach the three saved outputs as inputs. Use the same stage settings and leave PCM_REPORT_OVERRIDE empty. Attach the previous completed stage for S2 onward. The GPU runner checks the entire requested range and stages one verified block at a time.")
    notebook.update(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python"}, "kaggle": {"accelerator": "none", "isInternetEnabled": True}})
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
