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
EPOCH2 = r'''    RNNT_INPUT="${RNNT_INPUT:-${RNNT_EPOCH1:-$PHASE_HOME/rnnt-full/__RUN__/PRIVATE-rnnt-full-recovery.tar.gz}}"
    if [[ ! -e "$RNNT_INPUT" || ! -f "$ARCHIVE" ]]; then
        echo 'Attach the Notebook 22 recovery from __RUN__ and cv27-download.' >&2
        exit 1
    fi
    args=()
    if [[ -n "$RESUME_DIR" ]]; then args+=(--resume-dir "$RESUME_DIR"); fi
'''

CACHED = r'''    RNNT_INPUT="${RNNT_INPUT:-${RNNT_EPOCH__PARENT__:-$PHASE_HOME/rnnt-epoch__PARENT__/__RUN__/PRIVATE-rnnt-epoch__PARENT__-recovery.tar.gz}}"
    BASE_DIR="$RNNT_INPUT"
    if [[ -f "$BASE_DIR" ]]; then BASE_DIR="$(dirname "$BASE_DIR")"; fi
    FBANK_INPUT="${FBANK_INPUT:-${RNNT_FBANK:-__CACHE_ROOT__/PRIVATE-fbank}}"
    if [[ ! -e "$RNNT_INPUT" || ! -f "$FBANK_INPUT/ready.json" || ! -f "$FBANK_INPUT/index.json" || ! -f "$FBANK_INPUT/features.f32" ]]; then
        echo 'Attach the epoch __PARENT__ recovery and the complete PRIVATE-fbank folder from Notebook 25.' >&2
        exit 1
    fi
    args=(--cache "$FBANK_INPUT" --cache-sha256 "__CACHE_SHA__")
    if [[ -n "$RESUME_DIR" ]]; then args+=(--resume-dir "$RESUME_DIR"); fi
    printf 'Pinned Fbank input %s\n' "$FBANK_INPUT"
'''

FOOTER = r'''    python - "$OUT" "$PROJECT" "$PHASE_VENV/bin/python" --policy "$OUT/__CONFIG__" \
        --rnnt "$RNNT_INPUT" __TRAIN__--icefall "$PHASE_HOME/icefall" \
        --clips "$CLIPS" __ARCHIVE__--out "$OUT" "${args[@]}" --authorized <<'LAUNCH'
import json
import os
from pathlib import Path
import sys
out = Path(sys.argv[1])
keys = ("PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES",
        "PYTHONNOUSERSITE", "PYTHONDONTWRITEBYTECODE", "NVIDIA_LIB_DIRS")
job = dict(out=str(out), project=sys.argv[2], log="__LOG__",
           argv=[sys.argv[3], "-u", str(out / "rnnt_full_train.py"), *sys.argv[4:]],
           environment={k: os.environ[k] for k in keys if k in os.environ})
pointer = Path("/tmp/surt-cv27-__MODE__-launch.json")
tmp = pointer.with_suffix("." + out.name)
tmp.write_text(json.dumps(job))
tmp.replace(pointer)
print("Ready to train in", out)
LAUNCH
} 2>&1 | tee "$CELL_LOG"
'''


def render(epoch=1):
    continuing = epoch > 1
    config = POLICY.with_name(f"rnnt_epoch{epoch}.json") if continuing else SPEC
    spec = json.loads(config.read_bytes())
    policy = json.loads(POLICY.read_bytes())
    number = str(21 + epoch)
    mode = f"epoch{epoch}" if continuing else "full"
    extra = 'TRAIN_INPUT=""  # Optional Notebook 20 recovery or verified train.jsonl.'
    if continuing:
        extra = f"# All manifests come from the Notebook {20 + epoch} recovery."
    cache_pin = spec.get("fbank", {}).get("ready_sha256")
    if cache_pin:
        extra += '\nFBANK_INPUT=""  # Optional path to the verified PRIVATE-fbank directory.'
    elif "fbank" in spec:
        extra += '\nFBANK_INPUT=""  # Optional previous PRIVATE-fbank folder.\nFBANK_SHA256=""  # fbank.ready_sha256 from its report.'
    yield (HEADER.replace("__PROJECT_SHA__", policy["training_project_sha"])
           .replace("__SOURCE_SETTING__", f'RNNT_INPUT=""  # Optional recovery path from Notebook {int(number)-1}.')
           .replace("__ENCODER_SETTING__", extra)
           .replace("__ATTEMPT__", mode).replace("ctc-controls", "rnnt-" + mode)
           .replace("ctc-control.log", "stage.log").replace("CTC control exit", "Staging exit")
           .replace("interrupted CTC", "interrupted RNN-T")
           .replace("the archive locator, notebook 18 settings and section 1", f"Notebook {number} sections 1 through 3")
           .replace("run settings and section 1.", f"run Notebook {number} sections 2 and 3.")
           .replace('    EPOCH_ONE="$PHASE_HOME/runs/cv27-p1-first-epoch-01"\n', ''))
    locate = EPOCH2 if continuing else LOCATE
    if epoch >= 3:
        locate = (locate.replace("RNNT_EPOCH1", f"RNNT_EPOCH{epoch-1}").replace("Notebook 22", f"Notebook {20+epoch}")
                  .replace("rnnt-full", f"rnnt-epoch{epoch-1}"))
    if cache_pin:
        cache_root = "$BASE_DIR"
        if "source_attempt" in spec["fbank"]:
            cache_root = "$PHASE_HOME/rnnt-epoch4/" + spec["fbank"]["source_attempt"]
        locate = (CACHED.replace("__CACHE_SHA__", cache_pin).replace("__PARENT__", str(epoch-1))
                  .replace("__CACHE_ROOT__", cache_root))
    elif "fbank" in spec:
        locate += '''    if [[ -n "$FBANK_INPUT" || -n "$FBANK_SHA256" ]]; then
        [[ -f "$FBANK_INPUT/ready.json" && "$FBANK_SHA256" =~ ^[0-9a-f]{64}$ ]] || {
            echo 'Supply both the PRIVATE-fbank directory and its ready SHA-256.' >&2
            exit 1
        }
        args+=(--cache "$FBANK_INPUT" --cache-sha256 "$FBANK_SHA256")
    fi
'''
    yield locate.replace("__RUN__", spec["attempt"])
    yield ACTIVATE.replace("Pilot input", "RNN-T input").replace("$PILOT_INPUT", "$RNNT_INPUT")
    paths = [config, HERE / "pilot_output_audit.py", HERE / "ctc_control.py", HERE / "ctc_continue.py",
             HERE / "ctc_full_train.py", HERE / "rnnt_transfer.py", HERE / "rnnt_full_train.py"]
    if "fbank" in spec:
        paths.append(HERE / "rnnt_fbank.py")
    for path in paths:
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if not body.endswith(b"\n") or b"CV27_END_SOURCE" in body:
            raise ValueError(f"Check file before embedding {path}")
        yield f"""    cat > "$OUT/{path.name}" <<'CV27_END_SOURCE'
{body.decode('ascii')}CV27_END_SOURCE
    printf '%s  %s\\n' '{digest}' "$OUT/{path.name}" | sha256sum --check
"""
    yield (FOOTER.replace("__CONFIG__", config.name).replace("__MODE__", mode)
           .replace("__ARCHIVE__", "" if cache_pin else '--archive "$ARCHIVE" ')
           .replace("__TRAIN__", "" if continuing else '--train "$TRAIN_INPUT" ')
           .replace("__LOG__", f"rnnt-{mode}.log" if continuing else "rnnt-full-train.log"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-notebook", action="store_true")
    epochs = parser.add_mutually_exclusive_group()
    for i in range(2, 7):
        epochs.add_argument(f"--epoch{i}", dest="epoch", action="store_const", const=i)
    args = parser.parse_args()
    epoch = args.epoch or 1
    mode = f"epoch{epoch}" if epoch > 1 else "full"
    stage = "".join(render(epoch))
    monitor = (HERE / "notebook_progress.py").read_text(encoding="ascii")
    monitor += f'\nTRAINING_OUTPUT = run_with_progress(Path("/tmp/surt-cv27-{mode}-launch.json"))\n'
    if args.sync_notebook:
        path = NOTEBOOK.with_name(f"{21+epoch}_persian_surt_cv27_rnnt_{mode}_kaggle.ipynb")
        notebook = json.loads(path.read_bytes())
        for label, body in (("stage", stage), ("train", monitor)):
            cell, = [c for c in notebook["cells"] if c.get("id") == label]
            cell.update(source=body.splitlines(keepends=True), outputs=[], execution_count=None)
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    # The pasteable version stages files through the same Bash magic. Training is launched by the kernel.
    if chr(39) * 3 in stage:
        raise ValueError("Unexpected embedded delimiter")
    print("stage = r" + chr(39)*3 + stage + chr(39)*3)
    print('get_ipython().run_cell_magic("bash", "", stage.split("\\n", 1)[1])')
    print(monitor, end="")
