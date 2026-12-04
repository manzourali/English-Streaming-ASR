"""Independent immutable runs; legacy experiment outputs are read only."""
import contextlib
import fcntl
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from streaming_asr.simulation.fastmss import sha256


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + f".partial-{os.getpid()}-{time.time_ns()}")
    with temporary.open("x") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)  # exclusive publish, never replace old evidence
    temporary.unlink()


def kaggle_only():
    if sys.platform != "linux" or not Path("/kaggle/working").is_dir():
        raise RuntimeError("Execution, tests, audio, models and acquisition are Kaggle-only")


def implementation_files():
    paths = [ROOT / "README.md"]
    for folder in ("scripts/persian_acoustic", "src/streaming_asr/simulation", "configs/persian_acoustic",
                   "scripts/surt_pilot", "scripts/surt_libricss_eval", "scripts/surt_base"):
        paths.extend(p for p in (ROOT / folder).rglob("*") if p.is_file() and
                     p.suffix in (".py", ".sh", ".json", ".txt"))
    paths.extend([ROOT / "configs/surt_base/pins.json", ROOT / "configs/surt_libricss_eval/pins.json",
                  ROOT / "configs/surt_libricss_eval/evaluation.json", ROOT / "configs/surt_pilot/pilot-v1.json",
                  ROOT / "configs/surt_pilot/user-access-evidence-v1.json",
                  ROOT / "configs/surt_base/requirements-kaggle.txt",
                  ROOT / "docs/patches/surt-simple-sampler.patch",
                  ROOT / "tests/test_persian_acoustic.py"])
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(paths))}


def init(run):
    kaggle_only()
    run = Path(run).resolve()
    if not run.is_relative_to(Path("/kaggle/working")):
        raise ValueError("Run must be under /kaggle/working")
    if subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Use a clean checkout of the exact user-pushed commit")
    run.mkdir(parents=True, exist_ok=False)
    (run / "logs").mkdir()
    write(run / "config.json", read(ROOT / "configs/persian_acoustic/phase1.json"))
    write(run / "pins.json", read(ROOT / "configs/surt_libricss_eval/pins.json"))
    write(run / "base-pins.json", read(ROOT / "configs/surt_base/pins.json"))
    write(run / "model-download.json", read(ROOT / "configs/surt_libricss_eval/model-download.json"))
    write(run / "implementation-lock.json", implementation_files())
    write(run / "repository.json", dict(commit=subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        audit="docs/experiments/persian_acoustic_phase1_audit_2026-12-04.md",
        full_run_approved=False, model_adaptation=False))


def verify(run):
    kaggle_only()
    run = Path(run)
    actual_commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    if actual_commit != read(run / "repository.json")["commit"]:
        raise RuntimeError("Project SHA differs from the exact pushed commit frozen in this run")
    if read(run / "implementation-lock.json") != implementation_files():
        raise RuntimeError("Implementation differs from frozen run; use a fresh attempt")
    if read(run / "config.json") != read(ROOT / "configs/persian_acoustic/phase1.json"):
        raise RuntimeError("Configuration drift; preserve run and initialize a new attempt")
    for name, origin in (("pins.json", "configs/surt_libricss_eval/pins.json"),
                         ("base-pins.json", "configs/surt_base/pins.json"),
                         ("model-download.json", "configs/surt_libricss_eval/model-download.json")):
        if read(run / name) != read(ROOT / origin):
            raise RuntimeError("Original SURT pin snapshot changed")
    return read(run / "config.json")


def budget(run, extra=0):
    cfg = read(Path(run) / "config.json")
    used = sum(p.stat().st_size for p in Path(run).rglob("*") if p.is_file())
    if used + extra > cfg["limits"]["disk_bytes"]:
        raise RuntimeError("Run disk cap exceeded")
    if shutil.disk_usage(run).free < extra + cfg["limits"]["min_free_bytes"]:
        raise RuntimeError("Insufficient free disk space")


def seal(run, paths):
    run = Path(run)
    return {str(Path(p).relative_to(run)): sha256(p) for p in sorted(set(paths))}


def verify_seal(run, files):
    root = Path(run).resolve()
    for name, digest in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256(path) != digest:
            raise RuntimeError("Sealed artifact changed or escaped the run")


@contextlib.contextmanager
def stage(run, name, resumable=False):
    verify(run)
    run = Path(run)
    with (run / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / f"{name}-completed.json").exists():
            result = read(run / f"{name}-completed.json")
            verify_seal(run, result["files"])
            yield False
            return
        started = (run / f"{name}-started.json").exists()
        if started and not resumable:
            raise RuntimeError(f"Interrupted/failed {name}; keep evidence and use a fresh run, not delete markers")
        marker = f"{name}-resume-{time.time_ns()}.json" if started else f"{name}-started.json"
        write(run / marker, dict(started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        try:
            yield True
        except BaseException as error:
            # Never serialize raw network/model exception text (may contain URLs).
            # Controlled local validation errors are useful evidence; redact
            # URLs and bearer credentials if a library included them.
            reason = re.sub(r"https?://\S+", "[URL omitted]", str(error))
            reason = re.sub(r"(?i)bearer\s+\S+", "Bearer [omitted]", reason)
            if type(error).__name__ not in {"ValueError", "RuntimeError", "TimeoutError", "AcquisitionStop", "CacheBoundary"}:
                reason = "Backend/storage failure; raw exception omitted to protect credentials"
            failure = run / f"{name}-failure-{time.time_ns()}.json"
            write(failure, dict(status="failed", error_type=type(error).__name__,
                  reason=reason[:2000]))
            raise RuntimeError(f"{name} failed ({type(error).__name__}): {reason[:1600]}. Evidence: {failure}") from None


def complete(run, name, details, paths):
    write(Path(run) / f"{name}-completed.json", dict(status="passed", **details, files=seal(run, paths)))
