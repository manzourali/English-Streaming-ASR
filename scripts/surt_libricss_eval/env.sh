#!/usr/bin/env bash
# Independent of the canonical worktrees/outputs used by phases 1A–2.
export EVAL=/kaggle/working/surt-libricss-eval
export PROJECT="$EVAL/project"
export RUN="$(cat "$EVAL/active-run.txt")"
test -d "$RUN/logs"
# Keep the legacy checkout as a read-only Git object seed. Every attempt gets a
# fresh working tree so restored/broken link placeholders cannot be inherited.
export ICEFALL_SEED="$EVAL/icefall"
export ICEFALL="$EVAL/source-trees/$(basename "$RUN")/icefall"
export RECIPE="$ICEFALL/egs/libricss/SURT"
export CUDA_VISIBLE_DEVICES=0
source /kaggle/working/surt-venv-py312/bin/activate
export PYTHONPATH="$PROJECT/scripts/surt_libricss_eval:$PROJECT/scripts/surt_base:$PROJECT/scripts:$ICEFALL:$RECIPE/dprnn_zipformer"
NVIDIA_LIB_DIRS="$(python -c 'import pathlib,sysconfig; p=pathlib.Path(sysconfig.get_path("purelib")); assert (p/"nvidia/cuda_nvrtc/lib/libnvrtc.so.12").is_file(); print(":".join(str(d) for d in sorted((p/"nvidia").glob("*/lib"))))')"
export LD_LIBRARY_PATH="$NVIDIA_LIB_DIRS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
