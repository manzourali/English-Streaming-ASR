#!/usr/bin/env bash
# Sourced by each notebook stage after loading the notebook settings.
export CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT/src:$PHASE_HOME/icefall"
source "$PHASE_VENV/bin/activate"
NVIDIA_LIB_DIRS="$(python -c 'from pathlib import Path; import sysconfig; p=Path(sysconfig.get_path("purelib"))/"nvidia"; print(":".join(str(d) for d in sorted(p.glob("*/lib"))))')"
export LD_LIBRARY_PATH="$NVIDIA_LIB_DIRS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
phase() {
    python "$PROJECT/scripts/surt_cv27_phase1/run.py" --attempt "$ATTEMPT" \
        --project-sha "$PROJECT_SHA" "$@"
}
