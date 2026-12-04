#!/usr/bin/env bash
export ACOUSTIC=/kaggle/working/persian-acoustic-phase1
export PROJECT="$ACOUSTIC/project"
export RUN="$(cat "$ACOUSTIC/active-run.txt")"
test -d "$RUN/logs"
source /kaggle/working/surt-venv-py312/bin/activate
export CUDA_VISIBLE_DEVICES=0
export ICEFALL="$ACOUSTIC/source-trees/$(basename "$RUN")/icefall"
export ASSETS="$ACOUSTIC/cache/model"
export ALIGN_ENV="$ACOUSTIC/alignment-env"
export ALIGN_MODEL="$ACOUSTIC/cache/persian-aligner"
export PYTHONPATH="$PROJECT/src:$PROJECT/scripts/persian_acoustic:$ACOUSTIC/simulation-overlay:$ICEFALL:$ICEFALL/egs/libricss/SURT/dprnn_zipformer"
NVIDIA_LIB_DIRS="$(python -c 'import pathlib,sysconfig; p=pathlib.Path(sysconfig.get_path("purelib")); assert (p/"nvidia/cuda_nvrtc/lib/libnvrtc.so.12").is_file(); print(":".join(str(d) for d in sorted((p/"nvidia").glob("*/lib"))))')"
export LD_LIBRARY_PATH="$NVIDIA_LIB_DIRS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
