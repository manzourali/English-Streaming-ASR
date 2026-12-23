"""Generate the private Kaggle quality-review and fixed-panels workflow."""

import json
from make_notebooks import ROOT, SOURCES, SETUP, cell, embedded_source

SOURCES = {
    **SOURCES,
    "cft_mounted_audio.py": ROOT / "src/streaming_asr/datasets/cft_mounted_audio.py",
    "cft_assembly_audio.py": ROOT / "src/streaming_asr/datasets/cft_assembly_audio.py",
    "assemble_data.py": ROOT / "scripts/surt_cft/assemble_data.py",
    "assembly.json": ROOT / "configs/surt_cft/assembly.json",
    "quality_freeze.py": ROOT / "scripts/surt_cft/quality_freeze.py",
    "quality_freeze.json": ROOT / "configs/surt_cft/quality_freeze.json",
}

SETTINGS = '''from pathlib import Path
GROUP = "quality-freeze"
GIGASPEECH_SUBSET = "s"
INPUT_ROOT = Path("/kaggle/input")
ASSEMBLY_OVERRIDE = ""  # Exact assembly-08600fca88d4 catalogue directory, if needed.
LIBRI_OVERRIDE = ""  # Original victorling/librispeech-clean root, if needed.
BATCH_SIZE = 12
REVIEWER = "researcher"
'''

RUNNER = '''def execute(action, *extra):
    command = [str(PYTHON), "-u", str(SOURCE_DIR / "quality_freeze.py"),
               "--action", action, "--root", str(ROOT), "--inputs", str(INPUT_ROOT),
               "--config", str(SOURCE_DIR / "quality_freeze.json"),
               "--assembly-config", str(SOURCE_DIR / "assembly.json"),
               "--policy", str(SOURCE_DIR / "dataset_preparation.json"),
               "--assembly-override", ASSEMBLY_OVERRIDE, "--libri-override", LIBRI_OVERRIDE, *extra]
    run_logged(command, action, ENV)


def show_batch(stage):
    import html
    from IPython.display import Audio, HTML, display
    execute("batch", "--stage", stage, "--batch-size", str(BATCH_SIZE))
    pointer = json.loads((ROOT / "latest-review-batch.json").read_text())
    if pointer["complete"]:
        print(f"{stage} review complete")
        return None
    path = Path(pointer["path"])
    batch = json.loads(path.read_text())
    for item in batch["items"]:
        label = f"{item['index']} | {item['key']} | {item['duration']:.2f} s"
        original = html.escape(item["text_original"])
        normalized = html.escape(item["text_normalized"])
        display(HTML(f"<b>{html.escape(label)}</b><br>{original}<br><small>Normalized: {normalized}</small>"))
        display(Audio(filename=str(path.parent / item["preview"])))
    print("Batch:", path.parent.name)
    print("Only accept a clip if the reference matches, one intelligible speaker is heard, and its condition is correct.")
    return path


def save_decisions(batch, accepted, rejected, accept_remaining):
    if batch is None:
        print("No pending batch to record.")
        return
    response = dict(accept=accepted, reject=rejected, accept_remaining=accept_remaining, reviewer=REVIEWER)
    execute("record", "--batch", str(batch), "--responses", json.dumps(response))

execute("prepare")
'''


def decision_cell(stage):
    return f'''# Fill only after listening to the current batch.
# Accepted indices can be provided individually, or accept remaining after rejecting failures.
ACCEPTED = []
REJECTED = {{}}  # Example: {{3: "reference_mismatch", 7: "multiple_speakers"}}
ACCEPT_REMAINING = False  # Set True only after listening and confirming every other displayed clip.
save_decisions(CURRENT_{stage.upper()}_BATCH, ACCEPTED, REJECTED, ACCEPT_REMAINING)'''


def main():
    path = ROOT / "notebooks/41_surt_cft_quality_freeze_kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cells = []
    def add(kind, source):
        cells.append(cell(kind, source, len(cells)))
    add("markdown", """# Notebook 41 — SURT CFT: quality review and fixed evaluation panels

    Complete the documented data preparation review before fitting the bilingual tokenizer. This notebook uses the final, pinned assembly `assembly-08600fca88d4` and checks every selected evaluation waveform. It does not run ASR, fit a tokenizer or train a model.

    **CPU, Internet on for environment setup, private notebook/output.** Attach:

    - Final Notebook 40 output `cft-data/assembly-cv27-mp3-v2/` containing all 87 corrected CV27 shards and final assembly catalogue.
    - Final outputs of Notebooks 37 (Neyshekar/MUSAN), 38 (LibriSpeech manifests), 39 (GigaSpeech), and the original `victorling/librispeech-clean` dataset.
    - On resume, any saved Notebook 41 output containing quality plan and review receipts. The original CV27 archive is no longer needed here.

    The workflow uses 8 diverse training examples per observed quality stratum. Each fixed Dev/Test panel contains 64 clips per group. EN-noisy consists of 32 verified synthetic LibriSpeech pairs and 32 individually reviewed natural GigaSpeech clips. Every selected CV27-clean and GigaSpeech-natural evaluation clip requires individual listening; curated LibriSpeech and Neyshekar references retain their source provenance and every selected audio waveform is verified. For the uncertain training cohorts, the reviewed sample supports a documented stratum selection policy; unreviewed train recordings remain sample-reviewed candidates. No full audio dataset is copied and no test scoring occurs.
    """)
    add("markdown", "## 1. Settings\n\nUse default batch size 12 for manageable listening. Set a path override only if mount discovery fails. The sample and panel sizes are pinned in the embedded quality configuration so they cannot drift during review.")
    add("code", SETTINGS)
    add("markdown", "## 2. Install the pinned CPU environment and embedded project source\n\nNo data download or secret is required. The source matches the corrected assembly and the setup uses the same pinned CPU environment.")
    setup = SETUP.replace('(ROOT / "cft-plan.json").exists() or (ROOT / "shards").exists() or any(ROOT.glob("catalog-*"))',
                          '(ROOT / "quality-plan.json").exists() or (ROOT / "decisions").exists() or any(ROOT.glob("freeze-*"))')
    setup = setup.replace('Path("/tmp/cft-dataset-runtime") / ROOT.name', 'Path("/tmp/cft-dataset-runtime") / "assembly"')
    add("code", embedded_source(SOURCES) + setup)
    add("markdown", "## 3. Verify inputs and build the training quality sample\n\nVerify the user-reviewed assembly report, immutable source manifests and all audio shard references. Recover compatible previous review state if available. Build a deterministic sample across CV27 energy-contrast bands, natural GigaSpeech source types, and the official/synthetic groups. The sample favors distinct known speakers or recording sources.")
    add("code", RUNNER)
    add("markdown", "## 4A. Listen to the next training review batch\n\nFor each displayed clip, check that the reference matches the words, speech is intelligible, there is only one intelligible speaker, and the declared condition is plausible. Clean speech should have low background noise. Natural noisy speech should have audible noise without another intelligible speaker. Synthetic noise should preserve intelligible speech. No model predictions are shown. Repeat 4A and 4B until Train review is complete.")
    add("code", 'CURRENT_TRAIN_BATCH = show_batch("train")')
    add("markdown", "## 4B. Record training decisions\n\nProvide the accepted and rejected clip numbers after listening. Rejection codes: `reference_mismatch`, `multiple_speakers`, `unintelligible`, `condition_mismatch`, `other`. To reduce typing, fill `REJECTED` and explicitly set `ACCEPT_REMAINING = True` after confirming all other clips in this batch. The default records no approval. Each review receipt is immutable and bound to the reference and rendered waveform. Reset the choices for each new batch.")
    add("code", decision_cell("train"))
    add("markdown", "## 5. Fix the training policy and create the held-out panel plan\n\nAll training samples must be reviewed. Strata whose samples all pass are retained by default. If a stratum has rejected examples, the cell prints its evidence and requires an explicit policy for that stratum. Set `STRATUM_POLICIES` using the printed key and one of `retain` (keep the cohort as sampled candidates and remove known failures), `reviewed_only` (keep individually accepted clips only), or `exclude`. A reference or multi-speaker failure excludes all variants of that recording from Train. No policy promotes Dev/Test recordings into Train. The panel plan uses exact normalized prompt membership in the final retained Train; CV27 balances familiar/unfamiliar prompts where both pools permit. Held-out review is independent of model performance.")
    add("code", '''STRATUM_POLICIES = {}  # Example: {"gigaspeech/natural/2": "reviewed_only"}
execute("train-freeze", "--policies", json.dumps(STRATUM_POLICIES))''')
    add("markdown", "## 6A. Listen to the next individually reviewed evaluation batch\n\nReview every selected CV27 clean and GigaSpeech natural condition clip. Dev and Test quality review occurs before any inference. Rejected items are replaced by the next ranked reserve from the same pool. No model score influences the panel. Repeat 6A and 6B until all manual evaluation targets are met.")
    add("code", 'CURRENT_PANELS_BATCH = show_batch("panels")')
    add("markdown", "## 6B. Record evaluation decisions\n\nUse the same reference, intelligibility, speaker and acoustic-condition criteria. The batch decision form is reset here; make an explicit decision after listening.")
    add("code", decision_cell("panels"))
    add("markdown", "## 7. Freeze Train, Dev and Test and verify every panel waveform\n\nSelect reviewed valid clips without using model output. Freeze 64 Dev and 64 Test clips per group. Select synthetic English noisy clips from the same base recordings as the paired English clean panel. Reread all 512 panel variants, verify waveform content and synthetic SNR, and check known speaker, source, base recording and audio-hash identities against training and the other held-out split. Save the private datasets, rendered waveform and reference hashes, noise recipes, cohort decisions, exact prompt-status counts and a small aggregate report. The resulting `ready_for_tokenizer` flag is for the frozen Train text, with the documented sample-level and cross-corpus limitations.")
    add("code", 'execute("finalize")')
    add("markdown", "## 8. Save and continue\n\n- Save Version with Files privately. Preserve `cft-data/quality-freeze/` including `PRIVATE-train.jsonl`, review decisions, plans and the final `freeze-*` output containing `PRIVATE-dev.jsonl`, `PRIVATE-test.jsonl`, noise recipes and `data-freeze.json`. The original audio stays in inputs from 37–40 and LibriSpeech.\n- Share only the final aggregate `data-freeze.json`. If an issue occurs, share aggregate counts or the relevant log, not private transcripts or audio.\n- To resume an interrupted review, attach the saved Notebook 41 output and original required inputs, then run sections 1–3 to restore the compatible review state. Continue at the appropriate review phase; completed decisions and a frozen training manifest are reused.\n- Use only the frozen Train text for the subsequent bilingual tokenizer; never use Dev/Test text for vocabulary fitting or model updates.")
    notebook.update(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python"}, "kaggle": {"accelerator": "none", "isInternetEnabled": True}})
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
