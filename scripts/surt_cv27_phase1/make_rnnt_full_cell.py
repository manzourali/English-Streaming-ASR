"""Generate the private Kaggle cell without importing the training stack."""
import argparse
import hashlib
import json

from make_ctc_cell import ACTIVATE, HEADER, HERE, POLICY


NOTEBOOK = HERE.parents[1] / "notebooks/22_persian_surt_cv27_rnnt_full_kaggle.ipynb"
SPEC = POLICY.with_name("rnnt_full_train.json")
LOCATE = r'''    RNNT_INPUT="${RNNT_INPUT:-${RNNT_PARENT:-$PHASE_HOME/rnnt-transfers/__RUN__/PRIVATE-rnnt-recovery.tar.gz}}"
    TRAIN_INPUT="${TRAIN_INPUT:-${CTC_TRANSFER_INPUT:-}}"
    if [[ ! -e "$RNNT_INPUT" || ! -e "$TRAIN_INPUT" || ! -f "$ARCHIVE" ]]; then
        echo 'Need the step-4412 Notebook 21 recovery, the Notebook 20 train manifest or bundle, and CV27.' >&2
        echo 'Run Notebook 22 sections 1 through 3 in a new session or set both absolute paths above.' >&2
        exit 1
    fi
    printf 'Training manifest source %s\n' "$TRAIN_INPUT"
    args=()
    if [[ -n "$RESUME_DIR" ]]; then args+=(--resume-dir "$RESUME_DIR"); fi
'''
FOOTER = r'''    python -u "$OUT/rnnt_full_train.py" --policy "$OUT/rnnt_full_train.json" \
        --rnnt "$RNNT_INPUT" --train "$TRAIN_INPUT" --icefall "$PHASE_HOME/icefall" \
        --clips "$CLIPS" --archive "$ARCHIVE" --out "$OUT" "${args[@]}" --authorized
} 2>&1 | tee "$CELL_LOG"
'''


def render():
    spec = json.loads(SPEC.read_bytes())
    policy = json.loads(POLICY.read_bytes())
    yield (HEADER.replace("__PROJECT_SHA__", policy["training_project_sha"])
           .replace("__SOURCE_SETTING__", 'RNNT_INPUT=""  # Optional absolute path to the Notebook 21 recovery.')
           .replace("__ENCODER_SETTING__", 'TRAIN_INPUT=""  # Optional Notebook 20 recovery or verified train.jsonl.')
           .replace("__ATTEMPT__", "full").replace("ctc-controls", "rnnt-full")
           .replace("ctc-control.log", "rnnt-full-train.log").replace("CTC control exit", "Full RNN-T exit")
           .replace("interrupted CTC", "interrupted full RNN-T")
           .replace("the archive locator, notebook 18 settings and section 1", "Notebook 22 sections 1 through 3")
           .replace("run settings and section 1.", "run Notebook 22 sections 2 and 3.")
           .replace('    EPOCH_ONE="$PHASE_HOME/runs/cv27-p1-first-epoch-01"\n', ''))
    yield LOCATE.replace("__RUN__", spec["attempt"])
    yield ACTIVATE.replace("Pilot input", "RNN-T input").replace("$PILOT_INPUT", "$RNNT_INPUT")
    for path in (SPEC, HERE / "pilot_output_audit.py", HERE / "ctc_control.py", HERE / "ctc_continue.py",
                 HERE / "ctc_full_train.py", HERE / "rnnt_transfer.py", HERE / "rnnt_full_train.py"):
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if not body.endswith(b"\n") or b"CV27_END_SOURCE" in body:
            raise ValueError(f"Check file before embedding {path}")
        yield f"""    cat > "$OUT/{path.name}" <<'CV27_END_SOURCE'
{body.decode('ascii')}CV27_END_SOURCE
    printf '%s  %s\\n' '{digest}' "$OUT/{path.name}" | sha256sum --check
"""
    yield FOOTER


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-notebook", action="store_true")
    args = parser.parse_args()
    cell = "".join(render())
    if args.sync_notebook:
        notebook = json.loads(NOTEBOOK.read_bytes())
        train, = [c for c in notebook["cells"] if c.get("id") == "train"]
        train.update(source=cell.splitlines(keepends=True), outputs=[], execution_count=None)
        NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(cell, end="")
