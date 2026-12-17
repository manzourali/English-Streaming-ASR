"""Render a copy/paste Kaggle cell without importing any training code."""
import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
POLICY = HERE.parents[1] / "configs/surt_cv27_phase1/ctc_control.json"

HEADER = r'''%%bash
set -euo pipefail
umask 077
PILOT_INPUT=""  # Optional absolute path to pilot-lr005.WlQKIj/PRIVATE-recovery.tar.gz.
__ENCODER_SETTING__
RESUME_DIR=""   # Optional unpacked, interrupted CTC output folder. Leave empty on first run.
ENV_FILE=/tmp/surt-cv27-phase1-notebook.env
PROBE_ROOT=/kaggle/working/surt-cv27-phase1/ctc-controls
mkdir -p "$PROBE_ROOT"
OUT="$(mktemp -d "$PROBE_ROOT/__ATTEMPT__.XXXXXX")"
CELL_LOG="$OUT/ctc-control.log"
trap 'rc=$?; printf "CTC control exit %s | %s\n" "$rc" "$CELL_LOG"; exit "$rc"' EXIT
{
    if [[ ! -r "$ENV_FILE" ]]; then
        echo 'Run the archive locator, notebook 18 settings and section 1 first.' >&2
        exit 1
    fi
    source "$ENV_FILE"
    TRAIN_SHA=__PROJECT_SHA__
    unset GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR GIT_INDEX_FILE
    PROJECT="$PHASE_HOME/source/$TRAIN_SHA"
    if [[ ! -d "$PROJECT/.git" || ! -x "$PHASE_VENV/bin/python" || ! -r "$PROJECT/scripts/surt_cv27_phase1/kaggle.sh" ]] ||
       ! actual="$(git -C "$PROJECT" rev-parse --verify HEAD)" || [[ "$actual" != "$TRAIN_SHA" ]] ||
       ! changes="$(git -C "$PROJECT" status --porcelain --untracked-files=no)" || [[ -n "$changes" ]]; then
        printf 'Set PROJECT_SHA=%s and ALLOW_SETUP=True, run settings and section 1.\n' "$TRAIN_SHA" >&2
        exit 1
    fi
    EPOCH_ONE="$PHASE_HOME/runs/cv27-p1-first-epoch-01"
    PILOT_REL=predictor-c-pilots/pilot-lr005.WlQKIj
    if [[ -z "$PILOT_INPUT" && -f "$PHASE_HOME/$PILOT_REL/PRIVATE-recovery.tar.gz" ]]; then
        PILOT_INPUT="$PHASE_HOME/$PILOT_REL/PRIVATE-recovery.tar.gz"
    fi
    if [[ -z "$PILOT_INPUT" ]]; then
        mapfile -d '' -t pilots < <(find /kaggle/input -type f -path '*/pilot-lr005.WlQKIj/PRIVATE-recovery.tar.gz' -print0)
        if (( ${#pilots[@]} == 1 )); then PILOT_INPUT="${pilots[0]}"; fi
    fi
    if [[ -z "$PILOT_INPUT" || ! -e "$PILOT_INPUT" ]]; then
        printf 'Set PILOT_INPUT to the mounted pilot-lr005.WlQKIj/PRIVATE-recovery.tar.gz.\n' >&2
        exit 1
    fi
'''

BASE_START = r'''    args=()
    if [[ -n "$RESUME_DIR" ]]; then
        args+=(--resume-dir "$RESUME_DIR")
    else
        if [[ -z "$START_INPUT" && -f "$EPOCH_ONE/audit/warm-start.pt" ]]; then
            START_INPUT="$EPOCH_ONE/audit/warm-start.pt"
        fi
        if [[ -z "$START_INPUT" ]]; then
            mapfile -d '' -t warm < <(find /kaggle/input -type f -path '*/cv27-p1-first-epoch-01/audit/warm-start.pt' -print0)
            if (( ${#warm[@]} )); then START_INPUT="${warm[0]}"; fi
        fi
        if [[ -z "$START_INPUT" && -f "$BASE_PT" ]]; then START_INPUT="$BASE_PT"; fi
        if [[ -z "$START_INPUT" ]]; then
            mapfile -d '' -t originals < <(find /kaggle/input -type f \( -name 'english-surt-base.pt' -o -path '*/cv27-p1-first-epoch-01/bundle/PRIVATE-recovery.tar.gz' \) -print0)
            if (( ${#originals[@]} )); then START_INPUT="${originals[0]}"; fi
        fi
        if [[ -z "$START_INPUT" || ! -f "$START_INPUT" ]]; then
            echo 'Mount the saved first epoch and set START_INPUT to its audit/warm-start.pt or bundle/PRIVATE-recovery.tar.gz.' >&2
            exit 1
        fi
        printf 'Encoder source (will verify SHA-256): %s\n' "$START_INPUT"
        args+=(--start "$START_INPUT")
    fi
'''

ZIPFORMER_START = r'''    args=(--zipformer-policy "$OUT/ctc_zipformer.json")
    if [[ -n "$RESUME_DIR" ]]; then
        args+=(--resume-dir "$RESUME_DIR")
    else
        if [[ -z "$ZIPFORMER_INPUT" && ! -f "$PHASE_HOME/cache/zipformer_base.pt" ]]; then
            mapfile -d '' -t candidates < <(find /kaggle/input -type f -name zipformer_base.pt -print0)
            if (( ${#candidates[@]} == 1 )); then ZIPFORMER_INPUT="${candidates[0]}"; fi
            if (( ${#candidates[@]} > 1 )); then
                echo 'Multiple mounted zipformer_base.pt files. Set ZIPFORMER_INPUT to the official file.' >&2
                exit 1
            fi
        fi
        if [[ -n "$ZIPFORMER_INPUT" ]]; then args+=(--start "$ZIPFORMER_INPUT"); fi
    fi
'''

ACTIVATE = r'''    printf 'Pilot input: %s\nOutput: %s\n' "$PILOT_INPUT" "$OUT"
    source "$PROJECT/scripts/surt_cv27_phase1/kaggle.sh"
    export PYTHONPATH="$PROJECT/scripts/surt_cv27_phase1:$PYTHONPATH"
    cd "$PROJECT"
'''

FOOTER = r'''    python -u "$OUT/ctc_control.py" --policy "$OUT/ctc_control.json" --pilot "$PILOT_INPUT" \
        --frozen "$EPOCH_ONE/freeze" --icefall "$PHASE_HOME/icefall" --clips "$CLIPS" \
        --archive "$ARCHIVE" --out "$OUT" "${args[@]}" --authorized
} 2>&1 | tee "$CELL_LOG"
'''


def render(zipformer=False):
    policy = json.loads(POLICY.read_text())
    setting = ('ZIPFORMER_INPUT=""  # Optional official zipformer_base.pt. Otherwise reuse cache or fetch on Kaggle.'
               if zipformer else 'START_INPUT=""  # Optional warm-start.pt, epoch-one PRIVATE-recovery.tar.gz or pinned English Base.')
    yield (HEADER.replace("__PROJECT_SHA__", policy["training_project_sha"])
           .replace("__ENCODER_SETTING__", setting).replace("__ATTEMPT__", "zipformer" if zipformer else "control"))
    yield ZIPFORMER_START if zipformer else BASE_START
    yield ACTIVATE
    sources = [POLICY, HERE / "pilot_output_audit.py", HERE / "ctc_control.py"]
    if zipformer:
        sources.extend((POLICY.with_name("ctc_zipformer.json"), HERE / "ctc_zipformer.py"))
    for path in sources:
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if path.name == "pilot_output_audit.py" and digest != policy["helper_sha256"]:
            raise ValueError("Review updated pilot helper before repinning")
        yield f"""    cat > "$OUT/{path.name}" <<'CV27_END_SOURCE'
{body.decode('utf-8')}CV27_END_SOURCE
    printf '%s  %s\\n' '{digest}' "$OUT/{path.name}" | sha256sum --check
"""
    yield FOOTER


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zipformer", action="store_true", help="Use the pinned single-speaker encoder")
    print("".join(render(parser.parse_args().zipformer)), end="")
