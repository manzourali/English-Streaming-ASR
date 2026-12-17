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
__SOURCE_SETTING__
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
'''

PILOT = r'''    PILOT_REL=predictor-c-pilots/pilot-lr005.WlQKIj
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

CONTINUE = r'''    saved=control.0fTova/PRIVATE-ctc-recovery.tar.gz
    if [[ -z "$CONTROL_INPUT" && -f "$PROBE_ROOT/$saved" ]]; then
        CONTROL_INPUT="$PROBE_ROOT/$saved"
    fi
    if [[ -z "$CONTROL_INPUT" ]]; then
        mapfile -d '' -t candidates < <(find /kaggle/input -type f -path "*/$saved" -print0)
        if (( ${#candidates[@]} == 1 )); then CONTROL_INPUT="${candidates[0]}"; fi
    fi
    if [[ -z "$CONTROL_INPUT" || ! -e "$CONTROL_INPUT" ]]; then
        echo "Attach the original SURT CTC output and set CONTROL_INPUT to $saved" >&2
        exit 1
    fi
    PILOT_INPUT="$CONTROL_INPUT"
    args=(--continue-policy "$OUT/ctc_continue.json")
    if [[ -n "$RESUME_DIR" ]]; then args+=(--resume-dir "$RESUME_DIR"); fi
'''

FULL_TRAIN = r'''    if [[ -z "$TRAIN_INPUT" ]]; then
        rel=runs/cv27-p1-first-epoch-01/freeze/train.jsonl
        bundle=runs/cv27-p1-first-epoch-01/bundle/PRIVATE-recovery.tar.gz
        if [[ -f "$PHASE_HOME/$rel" ]]; then
            TRAIN_INPUT="$PHASE_HOME/$rel"
        elif [[ -n "${FROZEN_DIR:-}" && -f "$FROZEN_DIR/train.jsonl" ]] &&
             printf '%s  %s\n' '__TRAIN_SHA256__' "$FROZEN_DIR/train.jsonl" | sha256sum --check --status; then
            TRAIN_INPUT="$FROZEN_DIR/train.jsonl"
        else
            mapfile -d '' -t manifests < <(find /kaggle/input -type f -path '*/freeze/train.jsonl' -print0)
            for candidate in "${manifests[@]}"; do
                if printf '%s  %s\n' '__TRAIN_SHA256__' "$candidate" | sha256sum --check --status; then
                    TRAIN_INPUT="$candidate"
                    break
                fi
            done
        fi
        if [[ -z "$TRAIN_INPUT" && -f "$PHASE_HOME/$bundle" ]]; then TRAIN_INPUT="$PHASE_HOME/$bundle"; fi
        if [[ -z "$TRAIN_INPUT" ]]; then
            mapfile -d '' -t bundles < <(find /kaggle/input -type f -path "*/$bundle" -print0)
            if (( ${#bundles[@]} == 1 )); then TRAIN_INPUT="${bundles[0]}"; fi
        fi
    fi
    if [[ -z "$TRAIN_INPUT" || ! -e "$TRAIN_INPUT" ]]; then
        echo 'Set TRAIN_INPUT to cv27-p1-first-epoch-01/freeze/train.jsonl or its bundle/PRIVATE-recovery.tar.gz.' >&2
        exit 1
    fi
    printf 'Frozen full train source: %s\n' "$TRAIN_INPUT"
    args+=(--train-input "$TRAIN_INPUT")
'''

RECOVER = r'''    saved=__SAVED_ATTEMPT__/PRIVATE-ctc-recovery.tar.gz
    if [[ -z "$RECOVERY_INPUT" ]]; then RECOVERY_INPUT="${CTC_RECOVERY_INPUT:-}"; fi
    if [[ -z "$RECOVERY_INPUT" ]]; then
        mapfile -d '' -t matches < <(find /kaggle/input -type f -path "*/$saved" -print0)
        if (( ${#matches[@]} == 1 )); then RECOVERY_INPUT="${matches[0]}"; fi
        if (( ${#matches[@]} == 0 )); then
            mapfile -d '' -t loose < <(find /kaggle/input -type f -name PRIVATE-ctc-recovery.tar.gz -print0)
            if (( ${#loose[@]} == 1 )); then RECOVERY_INPUT="${loose[0]}"; fi
        fi
    fi
    if [[ -z "$RECOVERY_INPUT" && -f "$PROBE_ROOT/$saved" ]]; then RECOVERY_INPUT="$PROBE_ROOT/$saved"; fi
    if [[ -z "$RECOVERY_INPUT" || ! -e "$RECOVERY_INPUT" ]]; then
        echo "Attach the private output containing $saved and set RECOVERY_INPUT if needed." >&2
        exit 1
    fi
    PILOT_INPUT="$RECOVERY_INPUT"
    args=(--continue-policy "$OUT/ctc_full_train.json" --recovery-policy "$OUT/ctc_recover.json")
    if [[ -n "$RESUME_DIR" ]]; then args+=(--resume-dir "$RESUME_DIR"); fi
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


def render(zipformer=False, continuation=False, full_train=False, recover=False):
    full_train = full_train or recover
    policy = json.loads(POLICY.read_text())
    source = 'PILOT_INPUT=""  # Optional absolute path to pilot-lr005.WlQKIj/PRIVATE-recovery.tar.gz.'
    attempt = "zipformer" if zipformer else "control"
    setting = ('ZIPFORMER_INPUT=""  # Optional official zipformer_base.pt. Otherwise reuse cache or fetch on Kaggle.'
               if zipformer else 'START_INPUT=""  # Optional warm-start.pt, epoch-one PRIVATE-recovery.tar.gz or pinned English Base.')
    if continuation:
        source = 'CONTROL_INPUT=""  # Optional full path to control.0fTova/PRIVATE-ctc-recovery.tar.gz.'
        setting = "# Continue the verified full CTC checkpoint from pass 3 to pass 6."
        attempt = "continue"
    if full_train:
        spec_path = POLICY.with_name("ctc_full_train.json")
        spec = json.loads(spec_path.read_text())
        source = f'CONTROL_INPUT=""  # Optional path to {spec["attempt"]}/PRIVATE-ctc-recovery.tar.gz.'
        setting = 'TRAIN_INPUT=""  # Optional path to the original freeze/train.jsonl or epoch-one PRIVATE-recovery.tar.gz.'
        attempt = "full-train"
    if recover:
        recovery_policy = POLICY.with_name("ctc_recover.json")
        previous = json.loads(recovery_policy.read_text())
        source = f'RECOVERY_INPUT=""  # Optional path to {previous["attempt"]}/PRIVATE-ctc-recovery.tar.gz.'
        setting = "# Resume the incomplete full CTC pass. No earlier experiment directory is required."
        attempt = "resume-full"
    yield (HEADER.replace("__PROJECT_SHA__", policy["training_project_sha"])
           .replace("__SOURCE_SETTING__", source).replace("__ENCODER_SETTING__", setting)
           .replace("__ATTEMPT__", attempt))
    if recover:
        yield RECOVER.replace("__SAVED_ATTEMPT__", previous["attempt"])
    elif full_train:
        yield (CONTINUE.replace("control.0fTova", spec["attempt"]).replace("ctc_continue.json", spec_path.name)
               .replace("original SURT CTC output", "sixth pass CTC output"))
        yield FULL_TRAIN.replace("__TRAIN_SHA256__", spec["full_train_sha256"])
    elif continuation:
        yield CONTINUE
    else:
        yield PILOT
        yield ZIPFORMER_START if zipformer else BASE_START
    yield ACTIVATE.replace("Pilot input", "CTC recovery") if continuation or full_train else ACTIVATE
    sources = [POLICY, HERE / "pilot_output_audit.py", HERE / "ctc_control.py"]
    if zipformer:
        sources.extend((POLICY.with_name("ctc_zipformer.json"), HERE / "ctc_zipformer.py"))
    if continuation:
        sources.extend((POLICY.with_name("ctc_continue.json"), HERE / "ctc_continue.py"))
    if full_train:
        sources.extend((spec_path, HERE / "ctc_continue.py", HERE / "ctc_full_train.py"))
    if recover:
        sources.extend((recovery_policy, HERE / "ctc_recover.py"))
    for path in sources:
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if path.name == "pilot_output_audit.py" and digest != policy["helper_sha256"]:
            raise ValueError("Review updated pilot helper before repinning")
        yield f"""    cat > "$OUT/{path.name}" <<'CV27_END_SOURCE'
{body.decode('utf-8')}CV27_END_SOURCE
    printf '%s  %s\\n' '{digest}' "$OUT/{path.name}" | sha256sum --check
"""
    if full_train:
        yield FOOTER.replace("ctc_control.py", "ctc_full_train.py").replace('--frozen "$EPOCH_ONE/freeze" ', '')
    else:
        yield FOOTER


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--zipformer", action="store_true", help="Use the pinned single-speaker encoder")
    mode.add_argument("--continue-ctc", action="store_true", help="Extend the reviewed CTC baseline")
    mode.add_argument("--full-train", action="store_true", help="One full CV27 pass from the reviewed sixth pass")
    mode.add_argument("--recover-full", action="store_true", help="Recover the halted full CTC pass from a single bundle")
    args = parser.parse_args()
    print("".join(render(args.zipformer, args.continue_ctc, args.full_train, args.recover_full)), end="")
