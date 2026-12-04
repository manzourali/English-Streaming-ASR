"""Independent gated experiment CLI. No implicit training or production."""
import argparse
import inspect
from pathlib import Path
import subprocess
import sys
import time

from common import ROOT, complete, init, read, seal, sha256, stage, verify, verify_seal, write


def preflight(run):
    with stage(run, "audit") as execute:
        if not execute:
            return
        sys.path.insert(0, str(ROOT / "scripts/surt_base"))
        from dependencies import audit, require
        dependencies = audit()
        require(dependencies)
        import importlib.metadata
        for name, version in (("omegaconf", "2.3.0"), ("hydra-core", "1.3.2"),
                              ("antlr4-python3-runtime", "4.9.3"), ("fastmss", "0.1.0"),
                              ("pybind11", "2.13.6"), ("pyroomacoustics", "0.8.6")):
            if importlib.metadata.version(name) != version:
                raise ValueError(f"Simulation overlay package mismatch: {name}")
        import fastmss
        import fastmss.simulator
        from streaming_asr.simulation.fastmss import FASTMSS_REVISION
        cfg = read(run / "config.json")
        if sha256(inspect.getfile(fastmss.simulator)) != cfg["fastmss"]["simulator_sha256"]:
            raise ValueError("FastMSS installed source differs from inspected revision")
        if FASTMSS_REVISION != cfg["fastmss"]["revision"] or cfg["speakers_per_meeting"] != 2:
            raise ValueError("Simulation version/two-speaker contract changed")
        checkout = run.parent.parent / "fastmss-source"
        installed = Path(inspect.getfile(fastmss)).parent
        if subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip() != FASTMSS_REVISION:
            raise ValueError("FastMSS checkout revision differs")
        import hashlib
        package_hashes = {}
        names = subprocess.check_output(["git", "-C", str(checkout), "ls-tree", "-r", "--name-only", "HEAD", "fastmss"], text=True).splitlines()
        for name in names:
            if name.endswith((".py", ".yaml")):
                blob = subprocess.check_output(["git", "-C", str(checkout), "show", f"HEAD:{name}"])
                path = installed / Path(name).relative_to("fastmss")
                if sha256(path) != hashlib.sha256(blob).hexdigest():
                    raise ValueError("Installed FastMSS package differs from pinned Git content")
                package_hashes[name] = sha256(path)
        report = dict(repository=read(run / "repository.json"), dependencies=dependencies,
                      audit="docs/experiments/persian_acoustic_phase1_audit_2026-12-04.md",
                      changes=read(run / "implementation-lock.json"),
                      fastmss_revision=FASTMSS_REVISION, fastmss_package_hashes=package_hashes,
                      existing_pipeline_modifications=False, checkpoint_modifications=False)
        write(run / "audit.json", report)
        complete(run, "audit", dict(repository_audit=True), [run / "audit.json", run / "implementation-lock.json"])


def review(run):
    verify(run)
    gates, paths = {}, []
    for gate in ("audit", "acquisition", "alignment", "simulation", "inference"):
        path = run / f"{gate}-completed.json"
        status = "not_passed"
        if path.exists():
            result = read(path)
            verify_seal(run, result["files"])
            paths.extend(run / name for name in result["files"])
            paths.append(path)
            status = result["status"]
        gates[gate] = status
    all_passed = all(status == "passed" for status in gates.values())
    report = dict(gates=gates, all_passed=all_passed,
                  full_generation_started=(run / "production-started.json").exists(),
                  full_generation_authorized=False, files=seal(run, paths),
                  interpretation="Acoustic/numerical feasibility only; no Persian recognition claim",
                  review_required="Inspect real audio, word timestamps, source integrity, diagnostics and artifact hashes before approving production")
    # A pending report is a dated snapshot. Only the complete five-gate report
    # has the stable filename that a later user approval may reference.
    target = run / ("five-gates.json" if all_passed else f"gate-status-{time.time_ns()}.json")
    if target.exists():
        if read(target) != report:
            raise ValueError("Existing review evidence changed")
    else:
        write(target, report)
    print("\n".join(f"{key}: {value}" for key, value in gates.items()))
    print(f"Review: {target}; automatic production: disabled")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["init", "audit", "acquire", "align", "smoke", "infer", "review",
                                        "calibrate", "full", "evaluate-full", "report", "bundle", "inherit-calibration", "inherit-prepared", "inherit-production"])
    p.add_argument("run", type=Path)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--icefall", type=Path)
    p.add_argument("--assets", type=Path)
    p.add_argument("--approval", type=Path)
    p.add_argument("--parent-run", type=Path)
    args = p.parse_args()
    run = args.run.resolve()
    if args.command == "init":
        init(run)
    elif args.command in ("inherit-calibration", "inherit-prepared", "inherit-production"):
        if args.parent_run is None or args.approval is None:
            p.error("inheritance requires --parent-run and that parent's --approval")
        from inherit import inherit_calibration
        inherit_calibration(run, args.parent_run, args.approval,
                            prepared_only=args.command == "inherit-prepared",
                            production_only=args.command == "inherit-production")
        preflight(run)
        if args.command != "inherit-prepared":
            review(run)
    elif args.command == "audit":
        preflight(run)
    elif args.command == "acquire":
        verify_seal(run, read(run / "audit-completed.json")["files"])
        from acquisition import acquire
        acquire(run)
    elif args.command == "align":
        if args.model_dir is None:
            p.error("align requires --model-dir")
        from prepare import align
        align(run, args.model_dir)
    elif args.command == "smoke":
        from generate import smoke
        smoke(run)
    elif args.command in ("infer", "evaluate-full"):
        if args.icefall is None or args.assets is None:
            p.error("inference requires --icefall and --assets")
        from diagnostics import evaluate
        evaluate(run, args.icefall, args.assets, full=args.command == "evaluate-full")
    elif args.command == "review":
        review(run)
    elif args.command in ("report", "bundle"):
        import report
        getattr(report, args.command)(run)
    else:
        from generate import calibration, full, require_approval
        if args.approval is None:
            p.error("calibrate/full require explicit --approval of these exact five gates")
        require_approval(run, args.approval)
        if args.command == "calibrate":
            calibration(run)
        else:
            full(run, args.approval)
    print(f"{args.command}: command completed; evidence retained in {run}")


if __name__ == "__main__":
    main()
