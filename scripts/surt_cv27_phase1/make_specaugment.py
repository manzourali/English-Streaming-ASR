"""Generate Notebook 31 and its pasteable cell without importing the training stack."""
import hashlib
import json
import re
from pathlib import Path

from make_rnnt_full_cell import HERE, POLICY, render

ROOT = HERE.parents[1]
NOTEBOOK = ROOT / "notebooks/31_persian_surt_cv27_specaugment_kaggle.ipynb"
CONFIG = POLICY.with_name("rnnt_epoch8.json")

SETTINGS = '''RNNT_OVERRIDE = ""  # Optional absolute path to the Notebook 28 recovery or epoch7.QSRcYn folder.
FBANK_OVERRIDE = ""  # Optional absolute path to Notebook 25 PRIVATE-fbank.
A_DONE = ""  # Completed A attempt directory, e.g. after B was interrupted.
B_DONE = ""  # Completed B attempt directory for comparison only.
A_RESUME = ""  # Interrupted A directory with at least progress-01.json.
B_RESUME = ""  # Interrupted B directory with at least progress-01.json.
'''

LOCATOR = '''
from pathlib import Path
import hashlib
import json
import os
import shlex
import shutil
import tempfile

def paired_inputs():
    def find(override, local, pattern, label):
        if override:
            result = Path(override)
        elif local.exists():
            result = local
        else:
            found = list(Path("/kaggle/input").glob(pattern))
            if len(found) != 1:
                raise ValueError(f"Found {len(found)} matches for {label}. Attach the private input or set its override.")
            result = found[0]
        if not result.is_absolute() or not result.exists():
            raise FileNotFoundError(f"Check the path to {label}")
        return result

    base = Path("/kaggle/working/surt-cv27-phase1")
    parent = base / "rnnt-epoch7/epoch7.QSRcYn"
    bundle = "PRIVATE-rnnt-epoch7-recovery.tar.gz"
    if not RNNT_OVERRIDE and not (parent / bundle).is_file() and not (parent / "rnnt-epoch7.json").is_file():
        archives = list(Path("/kaggle/input").glob("**/epoch7.QSRcYn/" + bundle))
        if len(archives) == 1:
            parent = archives[0]
        else:
            parent = find("", parent / "rnnt-epoch7.json", "**/epoch7.QSRcYn/rnnt-epoch7.json", "Notebook 28").parent
    else:
        parent = find(RNNT_OVERRIDE, parent, "", "Notebook 28")
    if parent.is_dir() and (parent / bundle).is_file():
        parent = parent / bundle
    if parent.is_dir() and not (parent / "PRIVATE-rnnt-071844.pt").is_file():
        raise FileNotFoundError("Attach the complete Notebook 28 attempt or its recovery bundle")
    folder = "epoch4.c8pCp4/PRIVATE-fbank"
    cache = find(FBANK_OVERRIDE, base / "rnnt-epoch4" / folder, "**/" + folder, "Notebook 25 cache")
    if (not all((cache / k).is_file() for k in ("ready.json", "index.json", "features.f32"))
            or hashlib.sha256((cache / "ready.json").read_bytes()).hexdigest() !=
            "1951cc44ce1bc94110859d46ebc8c0391089ed91d3d313e6f3848233b7dc1ece"):
        raise ValueError("Check the Notebook 25 PRIVATE-fbank folder")
    print("Epoch 7 input", parent, flush=True)
    print("Features", cache, flush=True)
    return parent, cache

def check_space(arms):
    used = sum(p.stat().st_size for root, dirs, names in os.walk("/kaggle/working")
               for p in (Path(root) / name for name in names) if not p.is_symlink() and p.is_file())
    free = min(19_500_000_000 - used, shutil.disk_usage("/kaggle/working").free)
    print(f"Working budget available {free/2**30:.2f} GiB", flush=True)
    if free < (4*arms + 0.5)*2**30:
        raise OSError("Use a fresh session with private read-only inputs. Preserve earlier outputs.")
'''

RUN = '''
def paired_experiment():
    jobs = [("A", A_DONE, A_RESUME), ("B", B_DONE, B_RESUME)]
    if any(done and resume for _, done, resume in jobs):
        raise ValueError("Choose either a completed run or a resume directory for each arm")
    pending = sum(not done for _, done, _ in jobs)
    if pending:
        parent, cache = paired_inputs()
        check_space(pending)
    root = Path("/kaggle/working/surt-cv27-phase1/rnnt-epoch8")
    root.mkdir(exist_ok=True, parents=True)
    comparison = Path(tempfile.mkdtemp(prefix="paired.", dir=root))
    for name, body in REVIEW_FILES.items():
        (comparison / name).write_text(body, encoding="ascii")
    folders = []
    for arm, done, resume in jobs:
        if done:
            output = Path(done)
        else:
            print(f"Starting arm {arm} from the epoch 7 parent | SpecAugment {arm == 'B'}", flush=True)
            params = dict(RNNT_INPUT=parent, FBANK_INPUT=cache, RESUME_DIR=resume, ARM=arm)
            prefix = "".join(f"{key}={shlex.quote(str(value))}\\n" for key, value in params.items())
            get_ipython().run_cell_magic("bash", "", prefix + STAGE.split("\\n", 1)[1])
            output = run_with_progress(Path("/tmp/surt-cv27-epoch8-launch.json"))
        if not output.is_absolute():
            raise ValueError("Enter an absolute attempt directory")
        report = json.loads((output / "rnnt-epoch8.json").read_bytes())
        if (report["status"] != "complete" or report["arm"] != arm or not report["full_epoch_complete"]
                or report["identity"]["source_hashes"] != json.loads(REVIEW_FILES["trainer-hashes.json"])
                or not (output / "PRIVATE-rnnt-epoch8-recovery.tar.gz").is_file()):
            raise RuntimeError(f"Check arm {arm} before continuing")
        print(f'{arm}_DONE = "{output}"', flush=True)
        folders.append(output)
    import sys
    log = comparison / "comparison.log"
    proc = subprocess.run([sys.executable, "-B", str(comparison / "specaugment_compare.py"), *map(str, folders)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.write_text(proc.stdout, encoding="utf-8")
    print(proc.stdout, flush=True)
    proc.check_returncode()
    return comparison / "specaugment-ab.json"

SPEC_REPORT = paired_experiment()
'''


def build():
    stage = "".join(render(8))
    # Use the same hash-checked trainer staging as the preceding single-pass runs.
    stage = stage[:stage.index('RNNT_INPUT=""')] + stage[stage.index('ENV_FILE='):]
    stage = stage.replace('ENV_FILE=/tmp/surt-cv27-phase1-notebook.env', '''ENV_FILE=/tmp/surt-cv27-spec31.env
for candidate in /tmp/surt-cv27-review30.env /tmp/surt-cv27-review29.env /tmp/surt-cv27-phase1-notebook.env; do
    if [[ ! -r "$ENV_FILE" ]]; then ENV_FILE="$candidate"; fi
done''').replace('epoch8.XXXXXX', 'epoch8-$ARM.XXXXXX')
    stage = stage.replace('    source "$ENV_FILE"', '''    source "$ENV_FILE"
    CLIPS="$PHASE_HOME/cache/clips"
    [[ "$ARM" == A || "$ARM" == B ]]''')
    stage = (stage.replace('--rnnt "$RNNT_INPUT"', '--arm "$ARM" --rnnt "$RNNT_INPUT"')
             .replace("Notebook 29", "Notebook 31").replace("Notebook 28 sections", "Notebook 31 sections")
             .replace("Notebook 31 sections 1 through 3", "Notebook 31 sections 1 and 2")
             .replace("Notebook 31 sections 2 and 3", "Notebook 31 sections 1 and 2"))
    sources = re.findall(r'cat > "\$OUT/([^"]+)" <<\x27CV27_END_SOURCE\x27\n(.*?)CV27_END_SOURCE\n', stage, re.S)
    hashes = {name: hashlib.sha256(body.encode("ascii")).hexdigest() for name, body in sources}
    if len(hashes) != 8 or chr(39)*3 in stage or '--arm "$ARM"' not in stage:
        raise ValueError("Unexpected trainer template")
    files = {p.name: p.read_text(encoding="ascii") for p in
             (CONFIG, HERE / "paired_review.py", HERE / "specaugment_compare.py")}
    files["trainer-hashes.json"] = json.dumps(hashes)
    return (LOCATOR + '\nSTAGE = r' + chr(39)*3 + stage + chr(39)*3 + '\nREVIEW_FILES = ' + repr(files) + '\n'
            + (HERE / "notebook_progress.py").read_text(encoding="ascii") + RUN)


if __name__ == "__main__":
    nb = json.loads(NOTEBOOK.read_bytes())
    previous = json.loads((ROOT / "notebooks/30_persian_surt_cv27_beam_kaggle.ipynb").read_bytes())
    template = {c["id"]: "".join(c["source"]) for c in previous["cells"]}
    nb["metadata"] = previous["metadata"]
    nb["cells"] = []

    def cell(label, text, code=False):
        data = dict(id=label, cell_type="code" if code else "markdown", source=text.splitlines(True), metadata={})
        if code:
            data.update(outputs=[], execution_count=None)
        nb["cells"].append(data)

    body = build()
    cell("overview", """# Persian RNN-T | Does light SpecAugment improve generalization?

Compare two independent continuations of step 71,844. Each arm uses all 30,411 training clips once, with the same batch order, optimizer and scheduler states, 24-second batch limit and greedy scoring. Only B masks time and frequency regions in the training batch. No test or personal speech is used.

Attach private Notebook 28 output (epoch7.QSRcYn recovery) and Notebook 25 features (epoch4.c8pCp4/PRIVATE-fbank). Use a T4, enable Internet for setup and leave at least 8.5 GiB free. Estimate 55-75 minutes for both passes plus setup. Keep the notebook private.
""")
    cell("settings-label", "## 1. Pin the checkout and environment\n")
    for label in ("settings", "setup"):
        if label == "setup":
            cell("setup-label", "## 2. Prepare the pinned runtime\n")
        cell(label, template[label].replace("review30.env", "spec31.env").replace("beam-review-", "spec31-"), True)
    cell("inputs-label", """## 3. Locate private inputs

Leave all overrides empty on the first run. For an interrupted arm, use its original attempt folder with at least one completed interval in the corresponding RESUME setting. For a completed arm, use its full folder in DONE to avoid retraining. Keep the original parent and cache mounted.
""")
    cell("inputs", SETTINGS + LOCATOR + '\npaired_inputs()\n', True)
    cell("train-label", """## 4. Run both arms and compare their final steps

Run only when ready to train. A is the unchanged control. B uses two time masks of up to 30 frames each (at most 5% each) and one frequency mask of 1-8 bins. A new run first reproduces 737 errors / 1,577 reference words on 256 validation clips. Checkpoints are written after 500 updates and at each quarter. Both arms also monitor the same 256 clean training clips. Wait for A and B to complete.

The primary comparison is final greedy WER for B minus A. Negative favors masking. Check the change against the epoch 7 parent as well. Treat the speaker interval as exploratory. Each arm separately preserves the best validation checkpoint, including the parent, and the final optimizer state.
""")
    cell("train", body, True)
    cell("review-label", """## 5. Save a private version with files

Share only specaugment-ab.json. Keep both attempt directories, both PRIVATE-rnnt-epoch8-recovery.tar.gz files and the feature input. The identical filenames belong to separate arms. Do not select weights using personal or test recordings.
""")
    cell("review", '''import json
scores = json.loads(SPEC_REPORT.read_bytes())
for name, row in scores["results"].items():
    print(name, row["word_errors"], "/", row["reference_words"], f'WER {row["wer"]:.2%}')
print("Final B minus A (pp)", scores["comparisons"]["B_minus_A"])
print("Aggregate report", SPEC_REPORT)
''', True)
    NOTEBOOK.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    out = ROOT / "outputs/31_cv27_specaugment_ab_cell.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text(SETTINGS + body, encoding="ascii")
