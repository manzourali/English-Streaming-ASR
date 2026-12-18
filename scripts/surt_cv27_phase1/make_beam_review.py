"""Generate Notebook 30 and its single pasteable Kaggle cell without model imports."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).parent.resolve()
ROOT = HERE.parents[1]
NOTEBOOK = ROOT / "notebooks/30_persian_surt_cv27_beam_kaggle.ipynb"
POLICY = ROOT / "configs/surt_cv27_phase1/beam_review.json"
HEADER = r'''%%bash
set -euo pipefail
umask 077
INCLUDE_PERSONAL=0  # Set to 1 to also reuse the five private WAVs and references from Notebook 29.
RUN_DIR=""         # Optional path to epoch7.QSRcYn from Notebook 28.
FBANK_DIR=""       # Optional path to PRIVATE-fbank from Notebook 25.
PERSONAL_DIR=""    # Optional path to the specific personal.* folder from Notebook 29.
BASE=/kaggle/working/surt-cv27-phase1/beam-reviews
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/beam4.XXXXXX")"
CELL_LOG="$OUT/stage.log"
trap 'rc=$?; printf "Staging exit %s | %s\n" "$rc" "$CELL_LOG"; exit "$rc"' EXIT
{
    SETTINGS=/tmp/surt-cv27-review30.env
    if [[ ! -r "$SETTINGS" ]]; then SETTINGS=/tmp/surt-cv27-review29.env; fi
    if [[ ! -r "$SETTINGS" ]]; then SETTINGS=/tmp/surt-cv27-phase1-notebook.env; fi
    if [[ ! -r "$SETTINGS" ]]; then echo "Run Notebook 30 sections 1 and 2 first."; exit 1; fi
    source "$SETTINGS"
    [[ "$INCLUDE_PERSONAL" == 0 || "$INCLUDE_PERSONAL" == 1 ]]
    unset GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR GIT_INDEX_FILE
    PROJECT="$PHASE_HOME/source/__PROJECT_SHA__"
    [[ "$(git -C "$PROJECT" rev-parse HEAD)" == "__PROJECT_SHA__" ]]
    [[ -z "$(git -C "$PROJECT" status --porcelain --untracked-files=no)" ]]
    source "$PROJECT/scripts/surt_cv27_phase1/kaggle.sh"
    export PYTHONPATH="$PROJECT/scripts/surt_cv27_phase1:$PYTHONPATH"
    cd "$PROJECT"
'''
END = r'''    python - "$OUT" "$PROJECT" "$PHASE_VENV/bin/python" "$PHASE_HOME/icefall" \
        "$RUN_DIR" "$FBANK_DIR" "$INCLUDE_PERSONAL" "$PERSONAL_DIR" <<'LAUNCH'
import json
import os
from pathlib import Path
import sys
out = Path(sys.argv[1])
keys = ("PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES",
        "PYTHONNOUSERSITE", "PYTHONDONTWRITEBYTECODE", "NVIDIA_LIB_DIRS")
job = dict(out=str(out), project=sys.argv[2], log="beam-review.log",
           argv=[sys.argv[3], "-u", str(out / "beam_review.py"), str(out), *sys.argv[4:]],
           environment={k: os.environ[k] for k in keys if k in os.environ})
pointer = Path("/tmp/surt-cv27-beam-review-launch.json")
tmp = pointer.with_suffix("." + out.name)
tmp.write_text(json.dumps(job))
tmp.replace(pointer)
print("Ready to decode in", out)
LAUNCH
} 2>&1 | tee "$CELL_LOG"
'''


def stage():
    yield HEADER.replace("__PROJECT_SHA__", json.loads(POLICY.read_bytes())["project_sha"])
    for path in (POLICY, HERE / "paired_review.py", HERE / "rnnt_fbank.py", HERE / "beam_review.py"):
        body = path.read_bytes()
        if not body.endswith(b"\n") or b"END_BEAM_SOURCE" in body:
            raise ValueError(f"Check file before embedding {path}")
        yield f"""    cat > "$OUT/{path.name}" <<'END_BEAM_SOURCE'
{body.decode('ascii')}END_BEAM_SOURCE
    printf '%s  %s\\n' '{hashlib.sha256(body).hexdigest()}' "$OUT/{path.name}" | sha256sum --check
"""
    yield END


if __name__ == "__main__":
    nb = json.loads(NOTEBOOK.read_bytes())
    script = "".join(stage())
    monitor = (HERE / "notebook_progress.py").read_text(encoding="ascii")
    monitor = (monitor.replace("Training", "Decoding").replace("training", "decoding")
               .replace("trainer", "decoder").replace("Step {progress", "Clip {progress"))
    monitor += '\nBEAM_OUTPUT = run_with_progress(Path("/tmp/surt-cv27-beam-review-launch.json"))\n'
    for label, body in (("stage", script), ("monitor", monitor)):
        cell, = [c for c in nb["cells"] if c["id"] == label]
        cell.update(source=body.splitlines(keepends=True), outputs=[], execution_count=None)
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if chr(39)*3 in script:
        raise ValueError("Unexpected embedded delimiter")
    dest = ROOT / "outputs/30_cv27_beam_review_cell.txt"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("stage = r" + chr(39)*3 + script + chr(39)*3 +
                    '\nget_ipython().run_cell_magic("bash", "", stage.split("\\n", 1)[1])\n' + monitor, encoding="ascii")
