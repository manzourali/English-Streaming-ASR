"""Generate Notebook 32 and a pasteable private-session development comparison."""
import hashlib
import json

from make_beam_review import END, HEADER, HERE, NOTEBOOK as TEMPLATE, ROOT

NOTEBOOK = ROOT / "notebooks/32_persian_surt_cv27_dev_review_kaggle.ipynb"
POLICY = ROOT / "configs/surt_cv27_phase1/dev_review.json"


def stage():
    settings = '''RUN_ROOT=""  # Optional absolute path to rnnt-epoch8 containing both full attempts.
ARCHIVE_FILE=""  # Optional path to the original CV27 Persian .tar.gz.
MINI_ROOT=""  # Optional root containing the original three mini ledgers.
BASE=/kaggle/working/surt-cv27-phase1/dev-reviews
'''
    first = HEADER[:HEADER.index("INCLUDE_PERSONAL=")] + settings + HEADER[HEADER.index('mkdir -p'):]
    first = first.replace("beam4.XXXXXX", "dev.XXXXXX").replace("Notebook 30", "Notebook 32")
    first = first.replace("    SETTINGS=/tmp/surt-cv27-review30.env", """    SETTINGS=/tmp/surt-cv27-dev32.env
    if [[ ! -r "$SETTINGS" ]]; then SETTINGS=/tmp/surt-cv27-spec31.env; fi
    if [[ ! -r "$SETTINGS" ]]; then SETTINGS=/tmp/surt-cv27-review30.env; fi""")
    first = first.replace('    [[ "$INCLUDE_PERSONAL" == 0 || "$INCLUDE_PERSONAL" == 1 ]]\n', '')
    yield first.replace("__PROJECT_SHA__", json.loads(POLICY.read_bytes())["project_sha"])
    for path in (POLICY, HERE / "paired_review.py", HERE / "rnnt_fbank.py", HERE / "dev_review.py"):
        body = path.read_bytes()
        if not body.endswith(b"\n") or b"END_DEV_SOURCE" in body:
            raise ValueError(f"Check file before embedding {path}")
        yield f"""    cat > "$OUT/{path.name}" <<'END_DEV_SOURCE'
{body.decode('ascii')}END_DEV_SOURCE
    printf '%s  %s\\n' '{hashlib.sha256(body).hexdigest()}' "$OUT/{path.name}" | sha256sum --check
"""
    yield (END.replace('"$RUN_DIR" "$FBANK_DIR" "$INCLUDE_PERSONAL" "$PERSONAL_DIR"',
                       '"$RUN_ROOT" "$ARCHIVE_FILE" "$MINI_ROOT"')
           .replace("beam_review.py", "dev_review.py").replace("beam-review", "dev-review"))


if __name__ == "__main__":
    nb = json.loads(NOTEBOOK.read_bytes())
    original = json.loads(TEMPLATE.read_bytes())
    template = {c["id"]: "".join(c["source"]) for c in original["cells"]}
    nb["metadata"] = original["metadata"]
    nb["cells"] = []

    def cell(label, text, code=False):
        data = dict(id=label, cell_type="code" if code else "markdown", source=text.splitlines(True), metadata={})
        if code:
            data.update(outputs=[], execution_count=None)
        nb["cells"].append(data)

    script = "".join(stage())
    monitor = (HERE / "notebook_progress.py").read_text(encoding="ascii")
    monitor = (monitor.replace("Training", "Decoding").replace("training", "decoding")
               .replace("trainer", "decoder").replace("Step {progress", "Clip {progress"))
    monitor += '\nDEV_OUTPUT = run_with_progress(Path("/tmp/surt-cv27-dev-review-launch.json"))\n'
    cell("overview", """# Persian RNN-T | Fresh CV27 development speakers

Compare B with the matched A endpoint at 79,386, the selected A checkpoint at 73,729 and the parent at 71,844. The primary metric is final B minus final A in normalized greedy WER percentage points. No training or test scoring occurs.

Use a private notebook with one T4, Internet for setup and at least 2 GiB free. Attach the full output of the session that ran Notebook 31 (both epoch8-A.dWOsJF and epoch8-B.Ye5Vot directories, including PRIVATE-parent), cv27-download, and surt-mini-1b-20261119-d. The two recovery archives alone are insufficient. No feature cache or API secret is needed.

The panel takes up to 2,048 official dev clips in seeded speaker rounds, excluding exact links to training, previous validation and known mini exposures. This is a new development sample, not a final quality estimate. Cross-release speaker identity and near duplicates remain open.
""")
    cell("settings-label", "## 1. Pin the runtime\n")
    for label in ("settings", "setup"):
        if label == "setup":
            cell("setup-label", "## 2. Verify the environment\n")
        cell(label, template[label].replace("review30.env", "dev32.env").replace("beam-review-", "dev-review-"), True)
    cell("stage-label", """## 3. Stage the read-only review

Leave overrides blank for discovery. Use RUN_ROOT for the directory containing both full attempts, ARCHIVE_FILE for the mounted tarball, and MINI_ROOT for the mini evidence root if necessary. After staging exits with code zero, run section 4.
""")
    cell("stage", script, True)
    cell("monitor-label", """## 4. Build the panel and decode

Allow roughly 15-35 minutes after setup. Archive hashing and sequential scans can take several minutes before the clip progress bar moves. Both the development manifest and predictions are private. The run uses temporary space for dev MP3s only. To retry, run section 3 again first.
""")
    cell("monitor", monitor, True)
    cell("review-label", """## 5. Review the paired evidence

Negative differences favor B. Read the primary interval first. Comparisons with the previous winner and selected A are secondary. The intervals reflect speaker sampling, not variation across training seeds. Keep all private files and share only dev-review.json.
""")
    cell("review", '''import json
report = json.loads((DEV_OUTPUT / "dev-review.json").read_bytes())
print("Clips", report["data"]["clips"], "Speakers", report["data"]["speakers"])
for name, row in report["results"].items():
    print(name, row["word_errors"], "/", row["reference_words"], f'WER {row["wer"]:.2%}')
for name, delta in report["comparisons"].items():
    print(name, round(delta["delta_wer_pp"], 3), "pp | 95% interval", delta["percentile_95_pp"])
print("Share", DEV_OUTPUT / "dev-review.json")
''', True)
    NOTEBOOK.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if chr(39)*3 in script:
        raise ValueError("Unexpected embedded delimiter")
    dest = ROOT / "outputs/32_cv27_dev_review_cell.txt"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("stage = r" + chr(39)*3 + script + chr(39)*3 +
                    '\nget_ipython().run_cell_magic("bash", "", stage.split("\\n", 1)[1])\n' + monitor, encoding="ascii")
