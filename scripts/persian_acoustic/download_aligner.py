"""Kaggle-only bounded public aligner asset download; no model execution.

Uses the existing persistent reservation ledger helper for model payloads.
Only small Hub metadata is queried before reserving each exact asset size.
"""
import argparse
import os
from pathlib import Path
import signal
import sys
import time
import urllib.request

from common import ROOT, budget, kaggle_only, read, sha256, verify_seal, write


def acquire(run, destination):
    kaggle_only()
    cfg = read(run / "config.json")["alignment"]
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "model-receipt.json"
    if receipt.exists():
        saved = read(receipt)
        if saved["model"] != cfg["model"] or saved["revision"] != cfg["revision"]:
            raise ValueError("Existing alignment cache identity differs")
        verify_seal(destination, saved["files"])
        print("Verified existing pinned Persian aligner cache; no download")
        return
    # Hub client supplies LFS SHA256 and exact sizes at the pinned revision.
    from huggingface_hub import HfApi
    import fcntl
    sys.path.insert(0, str(ROOT / "scripts/surt_libricss_eval"))
    from download_model import reserve
    def timeout(signum, frame):
        raise TimeoutError("Aligner acquisition wall budget exhausted")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(900)
    try:
        api = HfApi()
        info = api.model_info(cfg["model"], revision=cfg["revision"], files_metadata=True, timeout=30)
        if info.sha != cfg["revision"]:
            raise ValueError("Aligner Hub revision differs from pin")
        # This pinned repository has no tokenizer_config.json; the explicit
        # Wav2Vec2 processor/tokenizer can load its vocab and special-token map.
        wanted = {"config.json", "preprocessor_config.json", "special_tokens_map.json", "vocab.json", "pytorch_model.bin"}
        siblings = {s.rfilename: s for s in info.siblings if s.rfilename in wanted}
        if set(siblings) != wanted:
            raise ValueError("Pinned alignment snapshot lacks required assets")
        total = sum(s.size for s in siblings.values())
        if total > cfg["maximum_model_bytes"]:
            raise ValueError("Aligner payload exceeds separate model cap")
        budget(run, total)
        ledger_path = destination / "download-ledger.jsonl"
        if any(destination.iterdir()) and not ledger_path.exists():
            raise ValueError("Existing model cache has no transfer ledger")
        with ledger_path.open("a+") as ledger:
            fcntl.flock(ledger, fcntl.LOCK_EX | fcntl.LOCK_NB)
            files, declared = {}, {}
            for name in sorted(wanted):
                entry = siblings[name]
                target = destination / name
                lfs_hash = entry.lfs.sha256 if entry.lfs else None
                declared[name] = dict(bytes=entry.size, lfs_sha256=lfs_hash, git_blob_id=entry.blob_id)
                if target.exists():
                    # Small blobs are validated against their Git blob ID;
                    # large LFS payloads against API-pinned SHA256.
                    validate(target, entry.size, lfs_hash, entry.blob_id)
                    files[name] = sha256(target)
                    continue
                reserve(ledger, name, entry.size + 1, cfg["maximum_model_bytes"])
                partial = destination / f"{name}.partial-{time.time_ns()}"
                url = f'https://huggingface.co/{cfg["model"]}/resolve/{cfg["revision"]}/{name}'
                count = 0
                with urllib.request.urlopen(url, timeout=30) as response, partial.open("xb") as output:
                    while True:
                        block = response.read(min(1024 * 1024, entry.size + 1 - count))
                        if not block:
                            break
                        count += len(block)
                        if count > entry.size:
                            raise ValueError("Aligner response exceeds pinned size")
                        output.write(block)
                validate(partial, entry.size, lfs_hash, entry.blob_id)
                os.link(partial, target)
                partial.unlink()
                files[name] = sha256(target)
        write(receipt, dict(model=cfg["model"], revision=cfg["revision"], files=files,
                            api_integrity=declared, maximum_bytes=cfg["maximum_model_bytes"],
                            ledger_sha256=sha256(ledger_path)))
    except Exception as error:
        # urllib exceptions can contain signed redirect URLs; do not print them.
        safe = str(error) if type(error) in (ValueError, RuntimeError, TimeoutError) else "Public Hub network/filesystem failure; raw URL omitted"
        write(run / f"aligner-download-blocked-{time.time_ns()}.json",
              dict(error_type=type(error).__name__, reason=safe, http_status=getattr(error, "code", None)))
        raise RuntimeError(f"Pinned aligner download failed ({type(error).__name__}): {safe}; cache/ledger retained") from None
    finally:
        signal.alarm(0)


def validate(path, size, lfs_hash, blob_id):
    import hashlib
    if path.stat().st_size != size:
        raise ValueError("Aligner asset length mismatch")
    if lfs_hash:
        if sha256(path) != lfs_hash:
            raise ValueError("Aligner LFS SHA256 mismatch")
    else:
        content = path.read_bytes()
        if hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() != blob_id:
            raise ValueError("Aligner Git blob mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    acquire(args.run, args.destination)
