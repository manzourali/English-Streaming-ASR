"""Kaggle entry points for the independent CV27 Persian single-speaker phase."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import time

from corpus import DATASET, EPOCH_GATE, TECHNICAL_GATE, acquire, extract, freeze, frozen_receipt, prepare
from phase_common import BASE, CFG, FA, ROOT, atomic, head, read, sha, verify, write

HOME = Path("/kaggle/working/surt-cv27-phase1")
ICE = HOME / "icefall"
RUNS = HOME / "runs"
EPOCH2_PATH = ROOT / "configs/surt_cv27_phase1/epoch2.json"


def under_home(path):
    if not path.resolve().is_relative_to(HOME):
        raise ValueError(f"Recovery artifact outside {HOME}")
    return path.relative_to(HOME).as_posix()


def pack(path, members):
    manifest = {under_home(file): sha(file) for file in members}

    def archive(stream):
        with tarfile.open(fileobj=stream, mode="w:gz", compresslevel=1) as tar:
            info = tarfile.TarInfo("SHA256.json")
            data = (json.dumps(manifest, indent=2) + "\n").encode()
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            for file in members:
                tar.add(file, arcname=under_home(file), recursive=False)
    atomic(path, archive)


def restore(archive, *, train_validation_only=False):
    with tarfile.open(archive, "r:gz") as source:
        first = source.next()
        if first is None or first.name != "SHA256.json" or not first.isfile() or first.size > 1048576:
            raise ValueError("Invalid recovery index")
        with source.extractfile(first) as stream:
            manifest = json.load(stream)
        remaining = set(manifest)
        skipped = set()
        for member in iter(source.next, None):
            path = PurePosixPath(member.name)
            if (not member.isfile() or member.name not in remaining or len(path.parts) < 4
                    or path.parts[0] != "runs" or ".." in path.parts):
                raise ValueError("Unexpected recovery archive member")
            if train_validation_only and path.parts[-2:] in (("freeze", "test.jsonl"), ("freeze", "exclusions.jsonl")):
                skipped.add(member.name)
                remaining.remove(member.name)
                continue
            destination = HOME / path
            under_home(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                verify(destination, manifest[member.name])
            else:
                if shutil.disk_usage(HOME).free < member.size + CFG["data"]["disk_floor_bytes"]:
                    raise ValueError("Insufficient disk to restore recovery files")
                def copy(stream):
                    digest = hashlib.sha256()
                    with source.extractfile(member) as payload:
                        for chunk in iter(lambda: payload.read(1024**2), b""):
                            digest.update(chunk)
                            stream.write(chunk)
                    if digest.hexdigest() != manifest[member.name]:
                        raise ValueError("Recovery member SHA-256 mismatch")
                atomic(destination, copy)
            remaining.remove(member.name)
        if remaining:
            raise ValueError("Incomplete recovery archive")
    return {name: digest for name, digest in manifest.items() if name not in skipped}


def certification(audit, project_commit=None):
    receipt = read(audit / "audit.json")
    if (receipt["project_commit"] != (project_commit or head(ROOT))
            or receipt["icefall_revision"] != CFG["icefall_revision"]
            or receipt["config_sha256"] != sha(ROOT / "configs/surt_cv27_phase1/phase1.json")):
        raise ValueError("Architecture audit belongs to a different project checkout")
    return verify(audit / "warm-start.pt", receipt["warm_start_sha256"])


def training_identity(args, second_epoch):
    from fit import fingerprint

    parent_project = second_epoch["parent_project_sha"] if second_epoch is not None else None
    warm_start = certification(args.audit, parent_project)
    identity = fingerprint(args.frozen, head(ROOT), sha(warm_start))
    if second_epoch is not None:
        if identity["frozen_sha256"] != second_epoch["frozen_sha256"]:
            raise ValueError("The second epoch requires the original frozen manifests")
        identity["second_epoch_policy_sha256"] = sha(EPOCH2_PATH)
    return warm_start, identity


def bundle(args, out, second_epoch=None):
    from fit import best_of, epoch_one_identity, epoch_steps, load_state, load_verified_checkpoint
    from recognition import Recipe, export

    warm_start, identity = training_identity(args, second_epoch)
    data = frozen_receipt(args.frozen)
    state, _ = load_verified_checkpoint(args.latest, identity)
    scope = {}
    if data["gate"] == EPOCH_GATE:
        expected_clips = data["selected"]["train"]["clips"]
        epochs = 2 if second_epoch is not None else 1
        if (state["step"] != epochs * epoch_steps(expected_clips)
                or state["training_totals"]["utterances"] != epochs * expected_clips):
            raise ValueError("Finish the planned full epochs before exporting experimental weights")
        scope = dict(data_gate=data["gate"], quality_gate=data["quality_gate"],
                     use="experimental_handoff", completed_epochs=epochs,
                     completed_train_utterances=epochs * expected_clips,
                     limitations=data["limitations"])
    best = best_of(state["history"])
    if best is None:
        raise ValueError("No updated checkpoint has completed validation")
    selected = RUNS / best["checkpoint"]
    selected_identity = identity
    if second_epoch is not None and best["step"] <= epoch_steps(expected_clips):
        selected_identity = epoch_one_identity(identity, second_epoch)
    selected_state, selected_sha = load_verified_checkpoint(selected, selected_identity)
    handoff = out / "persian-recognizer.pt"
    recipe = Recipe(ICE)
    coverage = {}

    def save(stream):
        coverage.update(export(recipe, selected_sha, selected_state["model"], stream, scope=scope))

    atomic(handoff, save)
    from recognition import strict
    strict(recipe.single(), load_state(handoff)["model"])
    write(out / "export.json", dict(**coverage, serialized_export_strict_reload=True,
                                    selected=best, handoff_sha256=sha(handoff), identity=identity,
                                    selected_checkpoint_identity=selected_identity,
                                    scope=scope))
    tokenizer = out / "tokenizer"
    tokenizer.mkdir()
    for name in ("bpe.model", "tokens.txt"):
        shutil.copyfile(FA / name, tokenizer / name)

    audit_files = [args.audit / name for name in ("audit.json", "transfer.json", "architecture-contract.json")]
    audit_command = args.audit / "command.json"
    splits = ("train", "validation") if second_epoch is not None else ("train", "validation", "test")
    frozen_files = [args.frozen / "frozen.json"]
    if second_epoch is None:
        frozen_files.append(args.frozen / "exclusions.jsonl")
    frozen_files.extend(verify(args.frozen / f"{split}.jsonl", data["manifests"][split]) for split in splits)
    fit_files = [args.latest.parent / name for name in
                 ("fit.json", "updates.jsonl", "runtime.json", "command.json", "second-epoch-baseline.json")]
    fit_files = [path for path in fit_files if path.is_file()]
    # Keep baseline and selected model recoverable as well as the resume cursor.
    baseline = RUNS / state["history"][0]["checkpoint"]
    baseline_receipt = baseline.with_name("checkpoint-000000.json")
    verify(baseline, read(baseline_receipt)["sha256"])
    resume_models = [baseline, selected, args.latest]
    if second_epoch is not None:
        second_epoch_baseline = state["second_epoch_baseline"]
        parent = RUNS / second_epoch_baseline["checkpoint"]
        resume_models.append(verify(parent, second_epoch["parent_checkpoint_sha256"]))
    evaluation_receipts = [RUNS / entry["checkpoint"] for entry in state["history"]]
    evaluation_receipts = [path.with_name(f"checkpoint-{int(path.stem.split('-')[-1]):06}.json")
                           for path in evaluation_receipts]
    aggregate = [*audit_files, audit_command, frozen_files[0], out / "export.json",
                 *evaluation_receipts, *fit_files]
    # Include first-update evidence from the original one-step attempt and
    # aggregate fit summaries from any parent attempts in this lineage.
    for path in evaluation_receipts:
        for name in ("fit.json", "runtime.json", "updates.jsonl", "command.json", "second-epoch-baseline.json"):
            file = path.parent / name
            if file.is_file():
                aggregate.append(file)
    review = out / "review.tar.gz"
    pack(review, list(dict.fromkeys(aggregate)))
    recovery = out / "PRIVATE-recovery.tar.gz"
    pack(recovery, list(dict.fromkeys([*aggregate, *frozen_files, *resume_models,
                                      handoff, warm_start, *sorted(tokenizer.iterdir())])))
    write(out / "bundle-index.json", dict(review_sha256=sha(review), private_recovery_sha256=sha(recovery),
                                         latest=under_home(args.latest), selected=under_home(selected),
                                         audit=under_home(args.audit), frozen=under_home(args.frozen), scope=scope))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--project-sha", required=True)
    parser.add_argument("stage", choices=("audit", "acquire", "prepare", "freeze", "restore",
                                          "restore-clips", "fit", "bundle", "final-test"))
    for name in ("checkpoint", "archive", "clips", "candidates", "frozen", "audit", "resume",
                 "latest", "recovery"):
        parser.add_argument(f"--{name}", type=Path)
    freeze_mode = parser.add_mutually_exclusive_group()
    freeze_mode.add_argument("--gate", type=Path, help="Approved data gate receipt for the full protocol")
    freeze_mode.add_argument("--mini-ledgers", type=Path, help="Directory of pinned mini ledgers")
    parser.add_argument("--one-epoch", action="store_true", help="Freeze for one complete exploratory CV27 epoch")
    parser.add_argument("--second-epoch", action="store_true", help="Restore, fit or bundle the exploratory second epoch")
    parser.add_argument("--stop", type=int)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not Path("/kaggle/input").is_dir():
        parser.error("This experiment is intended to run in Kaggle")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{5,63}", args.attempt):
        parser.error("Use a unique 6–64 character attempt identifier")
    if not re.fullmatch("[0-9a-f]{40}", args.project_sha) or head(ROOT) != args.project_sha:
        parser.error("Expected the exact user-pushed project SHA")
    required = {
        "audit": ("checkpoint",), "acquire": ("archive",), "prepare": ("archive", "clips"),
        "freeze": ("candidates",), "restore": ("recovery",),
        "restore-clips": ("archive", "clips", "frozen"),
        "fit": ("audit", "frozen", "clips"), "bundle": ("audit", "frozen", "latest"),
        "final-test": ("audit", "frozen", "clips", "latest"),
    }
    for option in required[args.stage]:
        if getattr(args, option) is None:
            parser.error(f"{args.stage} requires --{option.replace('_', '-')}")
    if not args.authorized:
        parser.error("Explicit authorization for this stage is required")
    if args.stage == "freeze" and args.gate is None and args.mini_ledgers is None:
        parser.error("freeze requires --gate or --mini-ledgers")
    if args.one_epoch and (args.stage != "freeze" or args.mini_ledgers is None):
        parser.error("--one-epoch belongs to freeze with --mini-ledgers")
    data_gate = None
    if args.stage in ("restore-clips", "fit", "bundle", "final-test"):
        data_gate = frozen_receipt(args.frozen)["gate"]
    second_epoch = None
    if args.second_epoch and args.stage != "restore":
        if args.stage not in ("fit", "bundle") or data_gate != EPOCH_GATE:
            parser.error("--second-epoch requires restore, or fit/bundle with the original first-epoch freeze")
        if args.stage == "fit" and args.resume is None:
            parser.error("--second-epoch fit requires --resume")
        second_epoch = read(EPOCH2_PATH)
    if args.stage == "final-test" and data_gate != "APPROVED":
        parser.error("final-test requires the approved quality gate")
    if args.stage == "bundle" and data_gate == TECHNICAL_GATE:
        parser.error("One-step technical checkpoints are kept under fit/")
    if args.stage == "fit":
        if data_gate == TECHNICAL_GATE and (args.stop != 1 or args.resume is not None):
            parser.error("Technical freeze permits exactly one optimizer step from warm-start, without resume")
        if data_gate == EPOCH_GATE and args.stop is not None:
            parser.error("The full-epoch step budget is derived from the training manifest")
        if data_gate == "APPROVED" and args.stop is None:
            parser.error("fit with the approved quality gate requires --stop")
    out = RUNS / args.attempt / args.stage
    out.mkdir(parents=True, exist_ok=False)
    write(out / "command.json", dict(args=sys.argv[1:], project_commit=head(ROOT), seed=CFG["seed"],
                                    icefall_revision=CFG["icefall_revision"]))
    print(f"Evidence directory {out}", flush=True)

    if args.stage == "acquire":
        if not args.archive.is_file():
            if args.archive != HOME / "cache" / DATASET["filename"]:
                raise ValueError("Mounted CV27 archive is missing")
            args.archive.parent.mkdir(parents=True, exist_ok=True)
        acquire(args.archive, sys.stdin.readline().rstrip("\r\n"), out / "acquisition.json")
    elif args.stage == "restore":
        manifest = restore(args.recovery, train_validation_only=args.second_epoch)
        write(out / "restore.json", dict(recovery_sha256=sha(args.recovery), files=manifest))
    elif args.stage == "freeze":
        freeze(args.candidates, args.gate, out, mini_ledgers=args.mini_ledgers, one_epoch=args.one_epoch)
    elif args.stage == "bundle":
        bundle(args, out, second_epoch)
    elif args.stage == "restore-clips":
        from fit import load_frozen
        verify(args.archive, DATASET["archive_sha256"])
        splits = CFG["data"]["split_members"] if data_gate == "APPROVED" else ("train", "validation")
        expected = {row["source_id"]: row["original_sha256"]
                    for split in splits
                    for row in load_frozen(args.frozen, split)}
        missing = {name for name in expected if not (args.clips / name).is_file()}
        if missing:
            found = extract(args.archive, missing, args.clips,
                            time.monotonic() + CFG["data"]["preparation_seconds"])
            if found != missing:
                raise ValueError("Pinned archive is missing frozen clips")
        for name, digest in expected.items():
            verify(args.clips / name, digest)
        write(out / "restore-clips.json", dict(verified_clips=len(expected), extracted=len(missing)))
    else:
        from fit import Frontend, best_of, load_frozen, load_state, measure, runtime, train
        from recognition import Recipe, initialize, persian_tokenizer, strict

        sp, _ = persian_tokenizer()
        if args.stage == "prepare":
            prepare(args.archive, args.clips, out, sp)
            return
        env = runtime()
        recipe = Recipe(ICE)
        if args.stage == "audit":
            artifact = initialize(recipe, args.checkpoint, out)
            write(out / "audit.json", dict(project_commit=head(ROOT), icefall_revision=CFG["icefall_revision"],
                  config_sha256=sha(ROOT / "configs/surt_cv27_phase1/phase1.json"),
                  source_sha256=CFG["source_sha256"], checkpoint_sha256=BASE["assets"]["exp/surt_base/pretrained.pt"],
                  warm_start_sha256=sha(artifact), environment=env, model_args=CFG["base_args"]))
        else:
            warm_start, identity = training_identity(args, second_epoch)
            frontend = Frontend(args.clips)
            if args.stage == "fit":
                train(recipe, frontend, args.frozen, sp, out, identity=identity, warm_start=warm_start,
                      resume=args.resume, stop=args.stop, checkpoint_root=RUNS, second_epoch=second_epoch)
            else:
                state = load_state(args.latest, identity)
                winner = best_of(state["history"])
                if state["step"] != CFG["training"]["max_steps"] or winner is None:
                    raise ValueError("Finish the planned validation selection before the one-time final test")
                selected = RUNS / winner["checkpoint"]
                verify(selected, read(selected.with_name(f'checkpoint-{winner["step"]:06}.json'))["sha256"])
                model = recipe.single().cuda()
                strict(model, load_state(selected, identity)["model"])
                test = load_frozen(args.frozen, "test")
                scores = measure(model, recipe, frontend, test, sp,
                                 time.monotonic() + CFG["training"]["session_seconds"])
                write(out / "final-test.json", dict(selected=winner, test=scores, identity=identity))


if __name__ == "__main__":
    main()
