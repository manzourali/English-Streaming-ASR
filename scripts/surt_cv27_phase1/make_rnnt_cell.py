"""Render Notebook 21's standalone Kaggle cell without importing the training stack."""
import argparse
import hashlib
import json

from make_ctc_cell import ACTIVATE, HEADER, HERE, POLICY


NOTEBOOK = HERE.parents[1] / "notebooks/21_persian_surt_cv27_rnnt_transfer_kaggle.ipynb"
SPEC = POLICY.with_name("rnnt_transfer.json")

INPUT = r'''    saved=__ATTEMPT_NAME__/PRIVATE-ctc-recovery.tar.gz
    if [[ -z "$CTC_INPUT" ]]; then CTC_INPUT="${CTC_TRANSFER_INPUT:-}"; fi
    if [[ -z "$CTC_INPUT" && -f "$PHASE_HOME/ctc-controls/$saved" ]]; then
        CTC_INPUT="$PHASE_HOME/ctc-controls/$saved"
    fi
    if [[ -z "$CTC_INPUT" ]]; then
        mapfile -d '' -t matches < <(find /kaggle/input -type f -path "*/$saved" -print0)
        if (( ${#matches[@]} == 1 )); then CTC_INPUT="${matches[0]}"; fi
        if (( ${#matches[@]} == 0 )); then
            mapfile -d '' -t loose < <(find /kaggle/input -type f -name PRIVATE-ctc-recovery.tar.gz -print0)
            if (( ${#loose[@]} == 1 )); then CTC_INPUT="${loose[0]}"; fi
        fi
    fi
    if [[ -z "$CTC_INPUT" || ! -e "$CTC_INPUT" ]]; then
        echo "Attach the private output containing $saved and set CTC_INPUT if needed." >&2
        exit 1
    fi
    PILOT_INPUT="$CTC_INPUT"
    args=()
    if [[ -n "$RESUME_DIR" ]]; then args+=(--resume-dir "$RESUME_DIR"); fi
'''

FOOTER = r'''    python -u "$OUT/rnnt_transfer.py" --policy "$OUT/ctc_control.json" --pilot "$CTC_INPUT" \
        --transfer-policy "$OUT/rnnt_transfer.json" --icefall "$PHASE_HOME/icefall" \
        --clips "$CLIPS" --archive "$ARCHIVE" --out "$OUT" "${args[@]}" --authorized
} 2>&1 | tee "$CELL_LOG"
'''


def render():
    base = json.loads(POLICY.read_bytes())
    spec = json.loads(SPEC.read_bytes())
    yield (HEADER.replace("__PROJECT_SHA__", base["training_project_sha"])
           .replace("__SOURCE_SETTING__", 'CTC_INPUT=""  # Optional mounted path to the completed CTC bundle.')
           .replace("__ENCODER_SETTING__", "# Keep RESUME_DIR empty for the first RNN-T transfer.")
           .replace("__ATTEMPT__", "transfer").replace("ctc-controls", "rnnt-transfers")
           .replace("ctc-control.log", "rnnt-transfer.log").replace("CTC control exit", "RNN-T transfer exit")
           .replace("interrupted CTC", "interrupted RNN-T")
           .replace("the archive locator, notebook 18 settings and section 1", "notebook 21 sections 1 through 3")
           .replace("Set PROJECT_SHA=%s and ALLOW_SETUP=True, run settings and section 1.",
                    "Use PROJECT_SHA=%s and run sections 2 and 3 of notebook 21.")
           .replace('    EPOCH_ONE="$PHASE_HOME/runs/cv27-p1-first-epoch-01"\n', ''))
    yield INPUT.replace("__ATTEMPT_NAME__", spec["attempt"])
    yield ACTIVATE.replace("Pilot input", "Selected CTC recovery")
    for path in (POLICY, HERE / "pilot_output_audit.py", HERE / "ctc_control.py", SPEC, HERE / "rnnt_transfer.py"):
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if (not body.endswith(b"\n") or b"CV27_END_SOURCE" in body
                or (path == POLICY and digest != spec["control_policy_sha256"])
                or (path.name == "pilot_output_audit.py" and digest != base["helper_sha256"])):
            raise ValueError(f"Check file and pins before embedding {path}")
        yield f"""    cat > "$OUT/{path.name}" <<'CV27_END_SOURCE'
{body.decode('utf-8')}CV27_END_SOURCE
    printf '%s  %s\\n' '{digest}' "$OUT/{path.name}" | sha256sum --check
"""
    yield FOOTER


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-notebook", action="store_true", help="Update the experiment cell in notebook 21")
    args = parser.parse_args()
    cell = "".join(render())
    if args.sync_notebook:
        notebook = json.loads(NOTEBOOK.read_bytes())
        train, = [c for c in notebook["cells"] if c.get("id") == "train"]
        train.update(source=cell.splitlines(keepends=True), outputs=[], execution_count=None)
        NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(cell, end="")
