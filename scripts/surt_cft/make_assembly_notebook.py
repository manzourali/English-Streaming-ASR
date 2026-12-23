"""Build the English, standalone Kaggle notebook for CFT dataset assembly."""

import json
from make_notebooks import ROOT, SOURCES, SETUP, cell, embedded_source


SOURCES = {
    **SOURCES,
    "cft_mounted_audio.py": ROOT / "src/streaming_asr/datasets/cft_mounted_audio.py",
    "cft_assembly_audio.py": ROOT / "src/streaming_asr/datasets/cft_assembly_audio.py",
    "assemble_data.py": ROOT / "scripts/surt_cft/assemble_data.py",
    "assembly.json": ROOT / "configs/surt_cft/assembly.json",
}

SETTINGS = '''from pathlib import Path
GROUP = "assembly-cv27-mp3-v2"
GIGASPEECH_SUBSET = "s"
INPUT_ROOT = Path("/kaggle/input")
CV27_OVERRIDE = ""  # Set a full archive path only if autodiscovery fails.
LIBRI_OVERRIDE = ""  # Set the original LibriSpeech dataset root only if needed.
OUTPUT_LIMIT_GIB = 12  # Local CV27 MP3 shard tar cap, not the size of mounted inputs.
RESERVE_GIB = 2
'''

RUNNER = '''def execute(action):
    command = [str(PYTHON), "-u", str(SOURCE_DIR / "assemble_data.py"),
               "--action", action, "--root", str(ROOT), "--inputs", str(INPUT_ROOT),
               "--config", str(SOURCE_DIR / "assembly.json"),
               "--policy", str(SOURCE_DIR / "dataset_preparation.json"),
               "--archive-override", CV27_OVERRIDE, "--libri-override", LIBRI_OVERRIDE,
               "--output-limit-gib", str(OUTPUT_LIMIT_GIB), "--reserve-gib", str(RESERVE_GIB)]
    run_logged(command, action, ENV)

execute("inputs")
'''

PREVIEWS = '''# Optional: listen to the small, private development previews.
import json
from IPython.display import Audio, display
catalogues = list(ROOT.glob("assembly-*/assembly-review.json"))
if not catalogues:
    raise RuntimeError("Run section 6 first")
latest = max(catalogues, key=lambda p: p.stat().st_mtime).parent
report = json.loads((latest / "assembly-review.json").read_text())
for preview in report["previews"]:
    name = f"{preview['group']}-{preview['condition']}.flac"
    print(name)
    display(Audio(filename=str(latest / "PRIVATE-previews" / name)))
print("The private review queue contains deterministic train/dev references for the next quality review.")
'''


def main():
    path = ROOT / "notebooks/40_surt_cft_assembly_kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cells = []
    def add(kind, source):
        cells.append(cell(kind, source, len(cells)))
    add("markdown", """# Notebook 40 — SURT CFT: full CV27 audit and four-group assembly

    Prepare the bilingual single-speaker candidate inventory for the new CFT lineage. Reuse the reviewed outputs of Notebooks 37, 38 and 39 and the original mounted CV27 archive. No corpus download, GPU, ASR inference, tokenizer fitting or training is needed.

    **CPU / Internet on for environment setup / private notebook.** Add these inputs before running:

    - Final Notebook 37 output containing all 32 Neyshekar and MUSAN tasks (or all saved parts together).
    - Final Notebook 38 output containing all 69 LibriSpeech manifest chunks, and original `victorling/librispeech-clean` dataset.
    - Final Notebook 39 output containing all 19 GigaSpeech tasks under the repaired plan `2d2a08baab34b9f3838c694b` (or all saved parts using that plan).
    - Private saved CV27 archive `common-voice-scripted-speech-27-0-persia-9d86e98b.tar.gz` from `cv27-download`. The exact original archive must be present in Input.

    The first assembly run rejected every CV27 waveform because the legacy decoder used the estimated MP3 header frame count. This revised notebook uses the actual bounded decoded frame count. It writes to a new output directory, preserves the first run, reuses its exact verified metadata index if available, and never reuses its failed audio shards. Attach the saved original Notebook 40 output to recover the metadata in a fresh session; the previous local output is discovered automatically in an active session.

    The assembly reads the mounted sources and stores only new CV27 MP3 shards and private catalogue metadata. No synthetic waveform copies are generated at corpus scale. The output is a four-group **candidate** catalogue with fixed known split assignments. Quality review and final evaluation panel freeze follow this audit.
    """)
    add("markdown", "## 1. Settings\n\nThe defaults target an 18 GB session. Keep 2 GiB free and cap new CV27 audio at 12 GiB. If the mount names differ, set the corresponding override to its actual path. Resume partial CV27 work using the previous saved output(s) as additional Input.")
    add("code", SETTINGS)
    add("markdown", "## 2. Install the pinned CPU environment and embedded source\n\nAll relevant source files and their SHA-256 values are embedded here. Setup reuses the established uv and Python pins. It installs no training framework and needs no Secrets.")
    setup = SETUP.replace('(ROOT / "cft-plan.json").exists() or (ROOT / "shards").exists() or any(ROOT.glob("catalog-*"))',
                          '(ROOT / "cv27-inventory.json").exists() or (ROOT / "cv27-shards").exists() or any(ROOT.glob("assembly-*"))')
    setup = setup.replace('Path("/tmp/cft-dataset-runtime") / ROOT.name', 'Path("/tmp/cft-dataset-runtime") / "assembly"')
    add("code", embedded_source(SOURCES) + setup)
    add("markdown", "## 3. Verify the three prepared sources\n\nMatch the reviewed report and private manifest hashes, all pinned task receipts and accessible audio storage layouts. Verify both the original LibriSpeech mount and the CV27 archive size. Previously prepared input audio is read in place. If an input is missing, correct Add Input before continuing.")
    add("code", RUNNER)
    add("markdown", "## 4A. Audit all CV27 metadata and the compressed archive\n\nReuse the exactly pinned metadata inventory from the first Notebook 40 attempt when available. Otherwise stream the archive without extracting it and verify the exact archive SHA-256, five TSV hashes, all 395,173 original MP3 members and all 341,785 validated records. Retain the full official train and all eligible additional validated recordings for further audio inspection. Preserve official dev/test identities, exclude known held-out speakers and conflicting exact MP3 identities from the augmented train, and preserve original and normalized references. Prompt overlap is recorded separately during assembly.")
    add("code", 'execute("inventory")')
    add("markdown", "## 4B. Compare the old and corrected MP3 decoder on 32 actual training clips\n\nRun a deterministic bounded probe of 16 official train and 16 expanded validated clips. Compare failures, actual decoded frame counts, header differences and duration errors with the same original MP3s. The corrected decoder must retain training examples from both origins. Share the aggregate `cv27-decoder-probe-*.json`. Section 5 requires a successful probe for the current inventory. No evaluation or training is performed.")
    add("code", 'execute("probe")')
    add("markdown", "## 5. Decode and prepare CV27 candidates\n\nStream the archive a second time and check original MP3 hashes, decode, resample to real mono 16 kHz, measure duration and acoustic quality proxies, and save byte-identical MP3s in small indexed tar shards. Original bytes are decoded and waveform hashes rechecked on later reads. Each completed shard has its own receipt. A capped or interrupted session preserves complete shards; attach saved output(s) to a fresh session and rerun sections 1–5. Full decode can take substantially longer than the first inventory.")
    add("code", 'execute("prepare")')
    add("markdown", "## 6. Assemble the four data groups and build the review report\n\nRecheck previous source receipts and the complete CV27 audit. Protect official test and dev identities before train, deduplicate base recording IDs, original and normalized waveform hashes, and reuse the split-disjoint MUSAN bank. Write a private combined catalogue with clean, synthetic and natural conditions, shared-prompt indicators and unique base IDs. Keep natural-noise and clean-condition candidates marked for quality review. Known source and speaker IDs are checked across splits; cross-corpus speaker identity and re-encoded/trimmed duplicates require further evidence. A deterministic train/dev listening queue and small rendered dev previews are generated. No test scoring is performed.")
    add("code", 'execute("assemble")')
    add("markdown", "## 7. Optional private development previews\n\nListen to the saved examples and retain the review queue. These examples demonstrate the audio reader and synthetic SNR contract, not corpus-wide human acceptance.")
    add("code", PREVIEWS)
    add("markdown", "## 8. Save and continue\n\n- Save Version with Files privately. Preserve `cft-data/assembly-cv27-mp3-v2/` including the complete CV27 shards, index, receipts, source and catalogue. Keep all original inputs accessible in later sessions.\n- Share only the small `assembly-review.json` from the newest `assembly-*` directory and the aggregate decoder probe. The private catalogue, audio, noise references and review queue remain private.\n- If section 5 stopped, save and attach its completed output(s), then rerun sections 1–5, including the decoder probe. No new corpus download or manual copying is needed.\n- Final quality and fixed panel acceptance, potential Thomcles supplementation, and the bilingual vocabulary audit follow review of this report.")
    notebook.update(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python"}, "kaggle": {"accelerator": "none", "isInternetEnabled": True}})
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
