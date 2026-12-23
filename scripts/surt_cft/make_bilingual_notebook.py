"""Generate the private standalone Kaggle bilingual tokenizer notebook."""

import base64
import hashlib
import json
from make_notebooks import ROOT, SETUP, cell, embedded_source

SOURCES = {
    "build_bilingual_tokenizer.py": ROOT / "scripts/surt_cft/build_bilingual_tokenizer.py",
    "bilingual_tokenizer.py": ROOT / "src/streaming_asr/models/bilingual_tokenizer.py",
    "bilingual_tokenizer.json": ROOT / "configs/surt_cft/bilingual_tokenizer.json",
    "requirements-tokenizer.txt": ROOT / "configs/surt_cft/requirements-tokenizer.txt",
    "dataset_preparation.json": ROOT / "configs/surt_cft/dataset_preparation.json",
}
ASSETS = {f"{group}/{name}": ROOT / "assets" / directory / name
          for group, directory in (("english", "surt_lang_bpe_500"), ("historical_persian", "lang_bpe_500_fa"))
          for name in ("bpe.model", "tokens.txt")}

SETTINGS = '''from pathlib import Path
import re
import uuid
RUN_ID = globals().get("RUN_ID", "bilingual-" + uuid.uuid4().hex[:12])
if not re.fullmatch(r"[a-z0-9][a-z0-9-]{5,63}", RUN_ID):
    raise ValueError("Choose a unique, path-safe RUN_ID")
INPUT_ROOT = Path("/kaggle/input")
FREEZE_REPORT_OVERRIDE = ""  # Exact data-freeze.json path only if autodiscovery fails.
print("Run:", RUN_ID)
'''


def embedded_assets():
    cfg = json.loads(SOURCES["bilingual_tokenizer.json"].read_text())
    lines = ["# Original pinned SentencePiece assets, embedded byte-for-byte.", "import base64", "ASSETS_B64 = {"]
    hashes = {}
    for name, path in ASSETS.items():
        data = path.read_bytes()
        group, filename = name.split("/", 1)
        sha = hashlib.sha256(data).hexdigest()
        if sha != cfg[group]["sha256"][filename]:
            raise ValueError(f"Pinned tokenizer asset mismatch: {name}")
        hashes[name] = sha
        payload = base64.b64encode(data).decode("ascii")
        lines.append(f"    {name!r}: (")
        lines.extend(f"        {payload[i:i+120]!r}" for i in range(0, len(payload), 120))
        lines.append("    ),")
    lines += ["}", f"ASSET_HASHES = {hashes!r}"]
    return "\n".join(lines) + "\n"

ASSET_SETUP = '''
for name, encoded in ASSETS_B64.items():
    data = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(data).hexdigest() != ASSET_HASHES[name]:
        raise RuntimeError(f"Embedded tokenizer asset digest mismatch: {name}")
    path = SOURCE_DIR / "assets" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != ASSET_HASHES[name]:
            raise RuntimeError(f"Existing tokenizer asset differs: {name}")
    else:
        path.write_bytes(data)
print("Verified embedded English Base and historical Persian tokenizer files", flush=True)
'''

RUNNER = '''def execute(action):
    command = [str(PYTHON), "-u", str(SOURCE_DIR / "build_bilingual_tokenizer.py"),
               "--action", action, "--root", str(ROOT), "--inputs", str(INPUT_ROOT),
               "--config", str(SOURCE_DIR / "bilingual_tokenizer.json"), "--source", str(SOURCE_DIR),
               "--freeze-override", FREEZE_REPORT_OVERRIDE]
    run_logged(command, action, ENV)

execute("inputs")
'''


def main():
    path = ROOT / "notebooks/42_surt_cft_bilingual_tokenizer_kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cells = []
    def add(kind, source):
        cells.append(cell(kind, source, len(cells)))
    add("markdown", """# Notebook 42 — SURT CFT: bilingual tokenizer with English ID preservation

    Build the bilingual token space from the verified Notebook 41 data freeze `0de92b33faab37936cdde5b9a02969b88f8b56410340376f44b0505883066fd0`. Keep the official English SentencePiece Unigram model byte-for-byte, preserve its 500 model IDs, and fit a fresh 500-piece Persian BPE from the frozen Persian Train text. Merge only identical piece/type roles into a global vocabulary, then append new Persian pieces. The actual global vocabulary size is measured after training. The original blank, SOS/EOS and UNK remain 0, 1 and 2. Auxiliary #0 and #1 are outside model vocabulary size.

    **CPU, Internet on for pinned package setup, private notebook/output.** Attach only the final Notebook 41 output containing the approved `data-freeze.json`, `PRIVATE-train.jsonl` and the fixed Dev/Test manifests. Audio, earlier notebooks' outputs, Secrets, Git checkout and model weights are unnecessary. The original English and historical Persian tokenizer assets are embedded with verified SHA-256 values.

    The two local SentencePiece models are used through one global-ID tokenizer wrapper. English-only references use the exact original processor. Mixed words are routed deterministically with shared whitespace markers. The new Persian corpus uses Train only; the fixed Dev is used exclusively for post-fit coverage, and Test text is never parsed. This notebook creates the tokenizer artifact and its static model handoff contract. Model weight expansion, strict checkpoint reload and ASR baselines are later runtime work.
    """)
    add("markdown", "## 1. Settings\n\nKeep the generated RUN_ID for reruns in the same session. A new RUN_ID creates a separate output directory. Set the report override only when the pinned data freeze cannot be discovered.")
    add("code", SETTINGS)
    add("markdown", "## 2. Prepare the isolated pinned tokenizer environment\n\nThis self-contained cell verifies the embedded project sources plus the original binary model and token tables. It creates Python 3.12.10 with the existing uv pin and installs only SentencePiece 0.2.1 and protobuf 6.33.6. Source and logs are stored in the attempt directory.")
    setup = SETUP.replace('ROOT = Path("/kaggle/working/cft-data") / (GROUP + "-" + GIGASPEECH_SUBSET if GROUP == "gigaspeech" else GROUP)',
                          'ROOT = Path("/kaggle/working/cft-data/bilingual-tokenizer") / RUN_ID')
    setup = setup.replace('Path("/tmp/cft-dataset-runtime") / ROOT.name', 'Path("/tmp/cft-dataset-runtime") / "bilingual-tokenizer"')
    setup = setup.replace('requirements-data.txt', 'requirements-tokenizer.txt')
    setup = setup.replace('(ROOT / "cft-plan.json").exists() or (ROOT / "shards").exists() or any(ROOT.glob("catalog-*"))',
                          '(ROOT / "corpus-review.json").exists() or (ROOT / "artifact").exists() or (ROOT / "tokenizer-review.json").exists()')
    add("code", embedded_source(SOURCES) + embedded_assets() + setup + ASSET_SETUP)
    add("markdown", "## 3. Verify the frozen source and original tokenizers\n\nMatch the exact data-freeze report, Train/Dev/Test file digests, frozen split status, and both original 500-piece tokenizer ID tables. Test bytes are hashed for identity only. No Test reference is parsed.")
    add("code", RUNNER)
    add("markdown", "## 4. Build the private Persian fitting corpus\n\nScan the 765,933 frozen Train variants and verify the 633,382 distinct base recordings, including 334,320 Persian bases. Keep the existing NFC, Arabic Yeh/Kaf, ZWNJ and whitespace policy. Deduplicate base recordings and then exact normalized Persian sentences to avoid over-weighting synthetic variants or repeated prompts. Save the private sorted UTF-8 corpus and a small source receipt. No Dev/Test text enters fitting.")
    add("code", 'execute("corpus")')
    add("markdown", "## 5. Fit Persian BPE and construct the global ID table\n\nTrain with a fixed 500-piece Persian vocabulary and explicit special IDs, preserving the Persian alphabet, ZWNJ and Persian/ASCII digits. Verify real SentencePiece piece types. Copy the original English model and token table without modification. Append only new piece/type roles, generate both local-to-global mappings and the inverse table, and export a standalone bilingual wrapper plus the exact vocabulary-dependent weight handoff contract. The two SentencePiece model files remain separately usable.")
    add("code", 'execute("train")')
    add("markdown", "## 6. Audit encoding, decoding and coverage\n\nVerify exact English encode/decode identity against an independent original processor on the frozen English Train and Dev references. Check the new Persian alphabet, ZWNJ, digits, mixed-script examples, global bounds, reserved IDs, unknown-token counts, label lengths and round trips. Compare Persian coverage with the historical CV27-only BPE. Report per-group and unique-base Train/Dev coverage and metadata-only estimated encoder-frame ratios. The explicit `technical_tokenizer_passed` flag depends on structural checks and required round trips; unknown coverage is measured for review. Test remains reserved. Private issue examples are stored separately.")
    add("code", 'execute("audit")')
    add("markdown", "## 7. Package and verify the portable artifact\n\nCreate `bilingual-surt-tokenizer.zip` containing both local models, original and shared tables, global ID maps, wrapper, the model handoff contract, configuration, receipts and checksums. Reload the extracted artifact and repeat the fixed examples. The fitting corpus and private issue examples are excluded from the ZIP. Share only the aggregate reports and retain the ZIP privately for the next stage.")
    add("code", '''execute("package")
from IPython.display import FileLink, display
for name in ("tokenizer-review.json", "package-review.json", "bilingual-surt-tokenizer.zip"):
    path = ROOT / name
    print(f"{name} | {path.stat().st_size:,} bytes")
    display(FileLink(str(path)))''')
    add("markdown", "## 8. Save and continue\n\nSave Version with Files privately after section 7. Retain the ZIP and both aggregate reports. The private corpus and issue examples, if retained for recovery, stay in the private output directory. The subsequent SURT runtime must load the wrapper and use its actual global vocabulary size, preserve every English parameter row, initialize appended rows, check the exact vocabulary-indexed tensor roles in the pinned Icefall revision and verify strict reload. No checkpoint is changed here.")
    notebook.update(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                              "language_info": {"name": "python"}, "kaggle": {"accelerator": "none", "isInternetEnabled": True}})
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
