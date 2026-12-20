"""Assemble the Cell 35 private single-pass trainer without ML imports."""
from make_speed_cell import HERE, ROOT, SETTINGS, LOCATOR, stage

OPTIONS = '''EXPANDED_EPOCH = 1  # Run exactly one pass. Change only this to 2, 3, ... after review.
CANDIDATE_DIR = ""   # Optional path to new-speakers.m9mmdw_p from Cell 33C.
PREVIOUS_DIR = ""    # Only needed to resolve multiple complete predecessors.
''' + SETTINGS.replace("Interrupted speed attempt", "Interrupted expanded attempt for this pass")

RUN = '''
def start_expanded_pass():
    if type(EXPANDED_EPOCH) is not int or EXPANDED_EPOCH < 1:
        raise ValueError("Set EXPANDED_EPOCH to a positive integer.")
    inputs = training_inputs()
    home = Path("/kaggle/working/surt-cv27-phase1")
    mounted = Path("/kaggle/input")
    name = "new-speakers.m9mmdw_p"
    candidates = Path(CANDIDATE_DIR) if CANDIDATE_DIR else home / "validated-candidates" / name
    if not CANDIDATE_DIR and not candidates.exists():
        matches = list(mounted.glob("**/" + name))
        if len(matches) != 1:
            raise ValueError(f"Found {len(matches)} Cell 33C directories. Set CANDIDATE_DIR.")
        candidates = matches[0]
    for filename in ("validated-candidates.json", "PRIVATE-candidates.jsonl"):
        if not (candidates / filename).is_file():
            raise FileNotFoundError(candidates / filename)
    previous = PREVIOUS_DIR
    if EXPANDED_EPOCH > 1 and not previous:
        pattern = f"rnnt-expanded/epoch-{EXPANDED_EPOCH-1:02d}.*/expanded-review.json"
        matches = list(home.glob(pattern)) or list(mounted.glob("**/" + pattern))
        if len(matches) != 1:
            raise ValueError(f"Found {len(matches)} completed preceding passes. Check EXPANDED_EPOCH or set PREVIOUS_DIR.")
        previous = matches[0].parent
    if EXPANDED_EPOCH == 1 and previous:
        raise ValueError("Leave PREVIOUS_DIR empty on the first pass.")
    for location in (previous, RESUME_DIR, candidates):
        if location and (not Path(location).is_absolute() or not Path(location).is_dir()):
            raise ValueError(f"Expected an absolute input directory: {location}")
    inputs.update(PASS_NUMBER=EXPANDED_EPOCH, EPOCH_TAG=f"{EXPANDED_EPOCH:02d}",
                  PREVIOUS_INPUT=previous, CANDIDATE_INPUT=candidates)
    print("Expanded pass", EXPANDED_EPOCH, "| previous", previous or "epoch-7 parent", flush=True)
    settings = "".join(f"{key}={shlex.quote(str(value))}\\n" for key, value in inputs.items())
    get_ipython().run_cell_magic("bash", "", settings + STAGE.split("\\n", 1)[1])
    folder = run_with_progress(Path("/tmp/surt-cv27-expanded35-launch.json"))
    review = folder / "expanded-review.json"
    if not review.is_file():
        raise RuntimeError(f"Stop for review. Inspect {folder / 'rnnt-expanded.json'} and expanded-train.log.")
    result = json.loads(review.read_bytes())
    for name, point in result["endpoints"].items():
        print(name, "| step", point["step"], "| WER difference in pp vs A", point["comparisons"]["expanded_minus_A_final"])
    print("Share", review, "and", folder / "rnnt-expanded.json")
    return folder

EXPANDED_OUTPUT = start_expanded_pass()
'''

if __name__ == "__main__":
    script = "".join(stage(expanded=True))
    delimiter = "'" * 3
    if delimiter in script:
        raise ValueError("Unexpected embedded delimiter")
    monitor = (HERE / "notebook_progress.py").read_text(encoding="ascii")
    dest = ROOT / "outputs/35_cv27_expanded_train_cell.txt"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(OPTIONS + LOCATOR.replace("speed_inputs", "training_inputs")
                    + "STAGE = r" + delimiter + script + delimiter + "\n" + monitor + RUN, encoding="ascii")
