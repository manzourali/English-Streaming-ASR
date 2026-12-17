# Notebook 20, section 1. Run in the Kaggle kernel before installing the training environment.
from pathlib import Path
import hashlib
import os
import shutil
import tarfile
import tempfile

# Set a path here OR in a preceding cell. Empty strings enable automatic discovery.
ARCHIVE_OVERRIDE = globals().get("ARCHIVE_OVERRIDE", "")
RECOVERY_OVERRIDE = globals().get("RECOVERY_OVERRIDE", "")
NOTEBOOK18_VERSION = None  # None = latest. For "Version N" use the integer N, not scriptVersionId.
USE_KAGGLEHUB = True

INPUTS = Path("/kaggle/input")
WORK = Path("/kaggle/working")
ARCHIVE_NAME = "common-voice-scripted-speech-27-0-persia-9d86e98b.tar.gz"
ATTEMPT_NAME = "full-train.PEFlWe"
BUNDLE_NAME = "PRIVATE-ctc-recovery.tar.gz"
NOTEBOOK = "alimanzour77/notebook18"
RELATIVE = Path("surt-cv27-phase1/ctc-controls") / ATTEMPT_NAME / BUNDLE_NAME
CHECKPOINT = "PRIVATE-ctc-014433.pt"
# Only these seven files are read by the recovery runner. Never load a model in this cell.
EXPECTED = {
    "ctc-full-train.json": "7614d8357b16f912dc76f03c96d9383d3e0247a0ba03a8478464b11d354c05a8",
    "parent/ctc-continue.json": "1537be69b1cf8df4caece5463846f64f663ddfb9e5f5c186a62f928e20559d02",
    "freeze/frozen.json": "7b9e7252191406a9da794a0de3097377de1fdc6b46578ea2e0e0416fb744dcc6",
    "freeze/train.jsonl": "a310a7fd089f7185e5dc911f86f83aafb5d90647cfe6437689bfa00ac26abd10",
    "freeze/validation.jsonl": "ee9502db05b39b60ee6817ebc4046421f4baaa54966f74ca83b170d35552fe11",
    "PRIVATE-train-subset.jsonl": "400a74d1dae17ade5f8aae626ef1a42b106848d570fc499f8c0c2bc42286ea13",
    CHECKPOINT: "c623f77a2786ae1ea42e6aa4a6bfdcea42f999462a4722c8de9d75541e546711",
}


def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def verified_archive(path):
    needed = set(EXPECTED)
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            if item.name in {"ctc-control.json", "ctc-continue.json", "ctc-zipformer.json"}:
                return False
            if item.name not in EXPECTED:
                continue
            if item.name not in needed or not item.isfile() or not 0 < item.size <= 512 * 2**20:
                return False
            with archive.extractfile(item) as stream:
                if digest(stream) != EXPECTED[item.name]:
                    return False
            needed.remove(item.name)
    return not needed


def pack_verified_files(folder):
    # Covers both the original run folder and an already expanded recovery bundle.
    files = {}
    for name, expected in EXPECTED.items():
        alternate = folder / "PRIVATE-parent" / name.removeprefix("parent/")
        source = next((p for p in (folder / name, alternate) if p.is_file()), None)
        if source is None or not 0 < source.stat().st_size <= 512 * 2**20:
            return None
        with source.open("rb") as stream:
            if digest(stream) != expected:
                return None
        files[name] = source
    if shutil.disk_usage(WORK).free < sum(p.stat().st_size for p in files.values()) + 64 * 2**20:
        raise RuntimeError("Insufficient space to package the verified files. Use a fresh session.")
    target = Path(tempfile.mkdtemp(prefix="ctc-repacked-", dir=WORK)) / BUNDLE_NAME
    with tarfile.open(target, "x:gz", compresslevel=1, dereference=True) as archive:
        for name, source in files.items():
            archive.add(source, arcname=name, recursive=False)
    if not verified_archive(target):
        raise RuntimeError("Repacked recovery did not pass the SHA-256 checks.")
    print("Repacked seven verified files from", folder)
    return target


def check_candidate(path):
    try:
        if path.is_file() and path.name != CHECKPOINT and verified_archive(path):
            return path
        folder = path.parent if path.is_file() else path
        if folder.is_dir():
            for candidate in (folder / BUNDLE_NAME, folder / RELATIVE):
                if candidate != path and candidate.is_file() and verified_archive(candidate):
                    return candidate
            if (folder / CHECKPOINT).is_file():
                return pack_verified_files(folder)
    except (OSError, EOFError, tarfile.TarError) as error:
        print("Unreadable candidate", path, type(error).__name__)
    return None


def inventory():
    archives, bundles, folders = [], [], []
    for root, dirs, names in os.walk(INPUTS):
        dirs[:] = [d for d in dirs if d not in {"clips", "PRIVATE-clips", ".git", "site-packages"}]
        folder = Path(root)
        if ARCHIVE_NAME in names:
            archives.append(folder / ARCHIVE_NAME)
        if BUNDLE_NAME in names:
            bundles.append(folder / BUNDLE_NAME)
        if CHECKPOINT in names:
            folders.append(folder)
    if not archives:
        direct = INPUTS / "notebooks/alimanzour77/cv27-download/cv27-dataset" / ARCHIVE_NAME
        if direct.is_file():
            archives.append(direct)
    return sorted(archives), sorted(bundles, key=lambda p: p.parent.name != ATTEMPT_NAME), sorted(folders)


def find_recovery(bundles, folders):
    if RECOVERY_OVERRIDE:
        path = Path(RECOVERY_OVERRIDE)
        print("RECOVERY_OVERRIDE", path, "| exists", path.exists())
        if path.is_absolute() and path.exists():
            matched = check_candidate(path)
            if matched:
                return matched
        print("Override was not usable. Looking only for the pinned step 14433.")
    mounted = INPUTS / "notebooks" / NOTEBOOK / RELATIVE
    candidates = [WORK / RELATIVE, mounted, *WORK.glob("ctc-repacked-*/" + BUNDLE_NAME),
                  *bundles, mounted.parent, *folders]
    for p in dict.fromkeys(candidates):
        if not p.exists():
            continue
        matched = check_candidate(p)
        if matched:
            return matched
    print(f"No verified recovery on disk. Found {len(bundles)} bundle(s), {len(folders)} checkpoint folder(s).")
    if USE_KAGGLEHUB:
        handle = NOTEBOOK
        if NOTEBOOK18_VERSION is not None:
            if type(NOTEBOOK18_VERSION) is not int or NOTEBOOK18_VERSION < 1 or NOTEBOOK18_VERSION == 384297648:
                raise ValueError("Use the number shown after Version, not scriptVersionId=384297648.")
            handle += f"/versions/{NOTEBOOK18_VERSION}"
        print("Requesting", handle, "| file", RELATIVE)
        try:
            import kagglehub
            downloaded = Path(kagglehub.notebook_output_download(handle, path=RELATIVE.as_posix()))
        except Exception as error:
            # Do not log exceptions that might include signed download URLs or credentials.
            print("KaggleHub could not attach the requested file:", type(error).__name__)
        else:
            matched = check_candidate(downloaded)
            if matched:
                return matched
            print("The returned output did not contain the verified step 14433.")
    raise FileNotFoundError(
        "Use the Version N shown in notebook18 Output as NOTEBOOK18_VERSION, or attach only "
        "full-train.PEFlWe/PRIVATE-ctc-recovery.tar.gz as a private input. Keep cv27-download attached."
    )


ARCHIVE_INPUT = CTC_RECOVERY_INPUT = None
if not INPUTS.is_dir() or not WORK.is_dir():
    raise RuntimeError("Run this cell inside a private Kaggle notebook.")
archives, bundles, folders = inventory()
if ARCHIVE_OVERRIDE:
    archives = [Path(ARCHIVE_OVERRIDE)]
if len(archives) != 1 or not archives[0].is_absolute() or not archives[0].is_file():
    raise FileNotFoundError(f"Attach cv27-download or set ARCHIVE_OVERRIDE to the full file path. Matches: {archives}")
ARCHIVE_INPUT = archives[0]
print("CV27", ARCHIVE_INPUT)
CTC_RECOVERY_INPUT = find_recovery(bundles, folders)
print("Verified recovery | step 14433 | 7 SHA-256 matches")
print("Recovery", CTC_RECOVERY_INPUT)
