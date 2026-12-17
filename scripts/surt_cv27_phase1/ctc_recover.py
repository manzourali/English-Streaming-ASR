"""Recover the reviewed partial CTC pass without requiring the older experiment tree."""
import shutil
import tarfile

from phase_common import CFG, FA_PIN, ROOT, atomic, head, read, verify


def restore(args, base, spec, env):
    receipt = read(args.recovery_policy)
    bundle = args.pilot / "PRIVATE-ctc-recovery.tar.gz" if args.pilot.is_dir() else args.pilot
    if not bundle.is_file():
        raise FileNotFoundError(f"Mount {receipt['attempt']}/PRIVATE-ctc-recovery.tar.gz")
    # Keep only verified data. The archive's source files are never imported or executed.
    parent = args.out / "PRIVATE-parent"
    parent.mkdir()
    name = f"PRIVATE-ctc-{receipt['durable_step']:06}.pt"
    files = {
        "ctc-full-train.json": (parent / "ctc-full-train.json", 2),
        "parent/ctc-continue.json": (parent / "ctc-continue.json", 2),
        "freeze/frozen.json": (parent / "freeze/frozen.json", 8),
        "freeze/validation.jsonl": (parent / "freeze/validation.jsonl", 8),
        "freeze/train.jsonl": (parent / "freeze/train.jsonl", 128),
        "PRIVATE-train-subset.jsonl": (parent / "PRIVATE-train-subset.jsonl", 64),
        name: (args.out / name, 512),
    }
    with tarfile.open(bundle, "r|gz") as archive:
        for member in archive:
            if member.name not in files:
                continue
            target, limit = files.pop(member.name)
            if not member.isfile() or not 0 < member.size <= limit * 2**20:
                raise ValueError(f"Invalid recovery member: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as stream:
                atomic(target, lambda dest: shutil.copyfileobj(stream, dest))
    if files:
        raise ValueError(f"Wrong or incomplete recovery. Need {receipt['attempt']}. Missing {sorted(files)}")
    prior = read(verify(parent / "ctc-continue.json", spec["report_sha256"]))
    saved = read(verify(parent / "ctc-full-train.json", receipt["report_sha256"]))
    verify(args.out / name, receipt["checkpoint_sha256"])
    latest = saved["history"][-1]
    pins = saved["identity"]
    if (saved["attempt"] != receipt["attempt"] or saved["status"] != "incomplete"
            or saved["test_scored"] or saved["full_epoch_complete"]
            or saved["durable_step"] != saved["selected_step"] or latest["step"] != saved["durable_step"]
            or latest["step"] != receipt["durable_step"] or latest["interval"] != receipt["completed_intervals"]
            or latest["full_train_clips"] != receipt["durable_train_clips"]
            or latest["checkpoint"]["file"] != name or not latest["checkpoint"]["strict_model_reload"]
            or latest["checkpoint"]["sha256"] != receipt["checkpoint_sha256"]
            or saved["full_train_policy"] != spec or saved["plan"][-1]["step"] != receipt["target_step"]
            or prior["attempt"] != spec["attempt"] or pins["parent_report_sha256"] != spec["report_sha256"]
            or pins["parent_checkpoint_sha256"] != spec["checkpoint_sha256"]
            or pins["project_sha"] != head(ROOT) or pins["icefall_sha"] != CFG["icefall_revision"]
            or pins["versions"] != env["versions"] or pins["precision"] != env["precision"]
            or pins["tokenizer_sha256"] != FA_PIN["sha256"] or pins["seed"] != CFG["seed"]
            or pins["train_sha256"] != spec["full_train_sha256"]
            or prior["policy"] != dict(base, passes=spec["completed_passes"])):
        raise ValueError("Recovery disagrees with the reviewed interval-two checkpoint")
    for filename, digest in pins["source_hashes"].items():
        if filename == "ctc_full_train.py":
            if digest != receipt["previous_runner_sha256"]:
                raise ValueError("Unexpected original full-train runner")
        else:
            verify(args.out / filename, digest)
    verify(parent / "freeze/train.jsonl", spec["full_train_sha256"])
    verify(parent / "freeze/validation.jsonl", pins["validation_sha256"])
    verify(parent / "freeze/frozen.json", pins["frozen_sha256"])
    print(f"Verified {saved['attempt']} | durable step {latest['step']} | {latest['full_train_clips']} clips", flush=True)
    return parent, prior, saved


def check_space(out, policy, remaining, checkpoint_size):
    # Budget every pending checkpoint, best + latest for the tar, manifests and encoder export.
    budget = policy["min_free_bytes"] + (remaining + 2) * checkpoint_size + 384 * 2**20
    available = shutil.disk_usage(out).free
    print(f"Storage | free {available/2**30:.2f} GiB | budget {budget/2**30:.2f} GiB"
          f" including checkpoint reserve", flush=True)
    if available < budget:
        raise OSError("Insufficient space before training. Use a fresh session with prior outputs as read-only Input.")


def remaining_audio(slices, completed, lookup, seen, validation):
    required = {cut.id: lookup[cut.id] for part in slices[completed:] for batch in part for cut in batch}
    required.update({r["source_id"]: r for r in seen + validation})
    return list(required.values())


def clip_root(args, records):
    # The mounted output may already contain the original verified clip cache.
    paths = [args.clips]
    for folder in args.pilot.parents:
        if folder.name == "ctc-controls":
            paths.append(folder.parent / "cache/clips")
            break
    if args.resume_dir:
        paths.append(args.resume_dir / "PRIVATE-clips")
    roots = list(dict.fromkeys(p for p in paths if p.is_dir()))
    if not roots:
        return args.clips
    return max(roots, key=lambda p: sum((p / r["source_id"]).is_file() for r in records))
