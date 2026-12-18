"""Synchronize Notebook 29 and its pasteable cells without importing the model."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).parent.resolve()
ROOT = HERE.parents[1]
NOTEBOOK = ROOT / "notebooks/29_persian_surt_cv27_rnnt_review_kaggle.ipynb"
HEADER = r'''%%bash
set -euo pipefail
umask 077
RUN_DIR=""  # Optional absolute path to the saved epoch7.QSRcYn folder.
BASE=/kaggle/working/surt-cv27-phase1/paired-reviews
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/__MODE__.XXXXXX")"
CELL_LOG="$OUT/review.log"
trap 'rc=$?; printf "Review exit %s | %s\n" "$rc" "$CELL_LOG"; exit "$rc"' EXIT
{
'''
PERSONAL = r'''    # Each row contains an absolute personal WAV path and its verbatim reference.
    # Fill all five references, or leave all five empty for transcription only.
    cat > "$OUT/PRIVATE-input.json" <<'PAIRS'
[
    ["", ""],
    ["", ""],
    ["", ""],
    ["", ""],
    ["", ""]
]
PAIRS
    if ! grep -q '"/' "$OUT/PRIVATE-input.json"; then
        echo 'Skipped. Fill the five personal WAV paths above before running this cell.'
        exit 0
    fi
    SETTINGS=/tmp/surt-cv27-review29.env
    if [[ ! -r "$SETTINGS" ]]; then SETTINGS=/tmp/surt-cv27-phase1-notebook.env; fi
    source "$SETTINGS"
    unset GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR GIT_INDEX_FILE
    PROJECT="$PHASE_HOME/source/62ea30a99e621c26b2f73b275207b2b8705ceead"
    [[ "$(git -C "$PROJECT" rev-parse HEAD)" == 62ea30a99e621c26b2f73b275207b2b8705ceead ]]
    [[ -z "$(git -C "$PROJECT" status --porcelain --untracked-files=no)" ]]
    source "$PROJECT/scripts/surt_cv27_phase1/kaggle.sh"
    export PYTHONPATH="$PROJECT/scripts/surt_cv27_phase1:$PYTHONPATH"
    cd "$PROJECT"
'''
END = r'''    cat > "$OUT/paired_review.py" <<'END_REVIEW'
__BODY__END_REVIEW
    printf '%s  %s\n' '__HASH__' "$OUT/paired_review.py" | sha256sum --check
    __COMMAND__
} 2>&1 | tee "$CELL_LOG"
'''


def render(mode):
    source = (HERE / "paired_review.py").read_bytes()
    if not source.endswith(b"\n") or b"END_REVIEW" in source:
        raise ValueError("Invalid source delimiter")
    command = 'python3 -u "$OUT/paired_review.py" validation "$RUN_DIR" "$OUT"'
    if mode == "personal":
        command = '"$PHASE_VENV/bin/python" -u "$OUT/paired_review.py" personal "$RUN_DIR" "$OUT" "$PHASE_HOME/icefall"'
    return (HEADER.replace("__MODE__", mode) + (PERSONAL if mode == "personal" else "")
            + END.replace("__COMMAND__", command).replace("__HASH__", hashlib.sha256(source).hexdigest())
            .replace("__BODY__", source.decode("ascii")))


if __name__ == "__main__":
    nb = json.loads(NOTEBOOK.read_bytes())
    for label in ("validation", "personal"):
        cell, = [c for c in nb["cells"] if c["id"] == label]
        body = render(label)
        cell.update(source=body.splitlines(keepends=True), outputs=[], execution_count=None)
        path = ROOT / f"outputs/29_cv27_{label}_paired_cell.txt"
        path.parent.mkdir(exist_ok=True)
        path.write_text(body, encoding="ascii")
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
