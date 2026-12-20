"""Assemble the standalone Kaggle speed trial from source, without training imports."""
import hashlib
import json

from make_ctc_cell import HERE, POLICY
from make_beam_review import HEADER
from make_rnnt_full_cell import FOOTER

ROOT = HERE.parents[1]
CONFIG = POLICY.with_name("rnnt_speed.json")
SETTINGS = '''A_DIR = ""  # Optional path to epoch8-A.dWOsJF (full Notebook 31 output).
DEV_DIR = ""  # Optional path to dev.eHGraT (Notebook 32).
ARCHIVE_FILE = ""  # Optional path to the original CV27 Persian .tar.gz.
RESUME_DIR = ""  # Interrupted speed attempt with progress-01.json or later.
'''

LOCATOR = '''
from pathlib import Path
import shlex

def speed_inputs():
    def locate(override, relative, pattern):
        if override:
            result = Path(override)
        else:
            result = Path("/kaggle/working/surt-cv27-phase1") / relative
            if not result.exists():
                matches = list(Path("/kaggle/input").glob("**/" + pattern))
                if len(matches) != 1:
                    raise ValueError(f"Found {len(matches)} matches for {pattern}. Set the corresponding path above.")
                result = matches[0]
        if not result.is_absolute() or not result.exists():
            raise FileNotFoundError(result)
        return result

    a = locate(A_DIR, "rnnt-epoch8/epoch8-A.dWOsJF", "epoch8-A.dWOsJF")
    dev = locate(DEV_DIR, "dev-reviews/dev.eHGraT", "dev.eHGraT")
    name = "common-voice-scripted-speech-27-0-persia-9d86e98b.tar.gz"
    archive = locate(ARCHIVE_FILE, "cache/" + name, name)
    for path in (a / "rnnt-epoch8.json", a / "PRIVATE-parent/PRIVATE-rnnt-071844.pt",
                 a / "PRIVATE-parent/rnnt-epoch7.json", dev / "dev-review.json",
                 dev / "PRIVATE-dev.jsonl", dev / "PRIVATE-dev-predictions.jsonl", archive):
        if not path.is_file():
            raise FileNotFoundError(f"Attach full private outputs. Missing {path}")
    print("Matched control", a, "Development panel", dev, "Archive", archive, sep="\\n", flush=True)
    return dict(RNNT_INPUT=a, DEV_INPUT=dev, CV_ARCHIVE=archive, RESUME_DIR=RESUME_DIR)

'''
RUN = '''
def start_speed_trial():
    inputs = speed_inputs()
    settings = "".join(f"{key}={shlex.quote(str(value))}\\n" for key, value in inputs.items())
    get_ipython().run_cell_magic("bash", "", settings + STAGE.split("\\n", 1)[1])
    folder = run_with_progress(Path("/tmp/surt-cv27-speed34-launch.json"))
    review = folder / "speed-review.json"
    if not review.is_file():
        raise RuntimeError(f"Review the training status in {folder / 'rnnt-epoch8.json'} before continuing.")
    result = json.loads(review.read_bytes())
    print("C minus A in WER points", result["comparisons"]["C_minus_A_final"])
    print("Share", review, "and", folder / "rnnt-epoch8.json")
    return folder

SPEED_OUTPUT = start_speed_trial()
'''


def stage(expanded=False):
    base = "rnnt-expanded" if expanded else "speed-trials"
    prefix = "epoch-${EPOCH_TAG}" if expanded else "speed-C"
    header = HEADER[:HEADER.index('INCLUDE_PERSONAL=')] + f'BASE=/kaggle/working/surt-cv27-phase1/{base}\n'
    header += HEADER[HEADER.index('mkdir -p'):]
    header = header.replace("beam4.XXXXXX", prefix + ".XXXXXX").replace("Notebook 30", "Notebook 32")
    header = header.replace('    SETTINGS=/tmp/surt-cv27-review30.env', '''    SETTINGS=/tmp/surt-cv27-dev32.env
    if [[ ! -r "$SETTINGS" ]]; then SETTINGS=/tmp/surt-cv27-spec31.env; fi
    if [[ ! -r "$SETTINGS" ]]; then SETTINGS=/tmp/surt-cv27-review30.env; fi''')
    header = header.replace('    [[ "$INCLUDE_PERSONAL" == 0 || "$INCLUDE_PERSONAL" == 1 ]]', '''    CLIPS="$OUT/PRIVATE-raw"
    args=(--dev-dir "$DEV_INPUT")
    if [[ -n "$RESUME_DIR" ]]; then args+=(--resume-dir "$RESUME_DIR"); fi''')
    if expanded:
        header += '''    args+=(--candidate-dir "$CANDIDATE_INPUT" --expanded-epoch "$PASS_NUMBER")
    if [[ -n "$PREVIOUS_INPUT" ]]; then args+=(--previous-dir "$PREVIOUS_INPUT"); fi
'''
    yield header.replace("__PROJECT_SHA__", json.loads(POLICY.read_bytes())["training_project_sha"])
    config = CONFIG.with_name("rnnt_expanded.json") if expanded else CONFIG
    config_name = config.name if expanded else "rnnt_epoch8.json"
    paths = [config] + [HERE / name for name in (
        "pilot_output_audit.py", "ctc_control.py", "ctc_continue.py", "ctc_full_train.py",
        "rnnt_transfer.py", "rnnt_full_train.py", "speed_review.py", "dev_review.py",
        "paired_review.py", "rnnt_fbank.py")]
    if expanded:
        paths.append(HERE / "expanded_train.py")
    for path in paths:
        body = path.read_bytes()
        if not body.endswith(b"\n") or b"CV27_END_SOURCE" in body:
            raise ValueError(f"Check file before embedding {path}")
        name = config_name if path == config else path.name
        yield f"""    cat > "$OUT/{name}" <<'CV27_END_SOURCE'
{body.decode('ascii')}CV27_END_SOURCE
    printf '%s  %s\\n' '{hashlib.sha256(body).hexdigest()}' "$OUT/{name}" | sha256sum --check
"""
    yield (FOOTER.replace("__CONFIG__", config_name).replace("__MODE__", "expanded35" if expanded else "speed34")
           .replace("__ARCHIVE__", '--archive "$CV_ARCHIVE" ').replace("__TRAIN__", "")
           .replace("__LOG__", "expanded-train.log" if expanded else "speed-trial.log"))


if __name__ == "__main__":
    script = "".join(stage())
    if chr(39)*3 in script:
        raise ValueError("Unexpected embedded delimiter")
    monitor = (HERE / "notebook_progress.py").read_text(encoding="ascii")
    dest = ROOT / "outputs/34_cv27_speed_trial_cell.txt"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(SETTINGS + LOCATOR + "STAGE = r" + chr(39)*3 + script + chr(39)*3
                    + "\n" + monitor + RUN, encoding="ascii")
