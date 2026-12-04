"""Sealed recovery for calibration extension or generation-only segmentation."""
from pathlib import Path
from copy import deepcopy
import hashlib
import ast
import json
import math
import contextlib
import fcntl
import shutil
import subprocess

from common import ROOT, budget, complete, implementation_files, read, seal, sha256, stage, verify_seal, write


def calibration_extension(parent_config, child_config):
    old, new = deepcopy(parent_config), deepcopy(child_config)
    prior_cal, next_cal = old.pop("calibration"), new.pop("calibration")
    prior_profiles = prior_cal.pop("profiles")
    next_profiles = next_cal.pop("profiles")
    if (old != new or prior_cal != next_cal or not prior_profiles
            or next_profiles[:len(prior_profiles)] != prior_profiles
            or not len(prior_profiles) < len(next_profiles) <= 12):
        raise ValueError("Recovery permits only appending calibration profiles; all other config must match")
    return prior_profiles, prior_cal


def prepared_extension(parent_config, child_config):
    old, new = deepcopy(parent_config), deepcopy(child_config)
    old_generation, new_generation = old.pop("generation"), new.pop("generation")
    maximum = new_generation.pop("maximum_segment_seconds", None)
    old_generation.pop("maximum_segment_seconds", None)
    if (old != new or old_generation != new_generation or maximum is None
            or not math.isfinite(maximum) or not 0 < maximum <= 12):
        raise ValueError("Prepared recovery permits only changing word segmentation; all other config must match")


def production_extension(parent_config, child_config):
    old, new = deepcopy(parent_config), deepcopy(child_config)
    old_audio, new_audio = old.pop("audio"), new.pop("audio")
    old_audio.pop("overflow_peak_target", None)
    old_audio.pop("overflow_policy", None)
    target = new_audio.pop("overflow_peak_target", None)
    policy = new_audio.pop("overflow_policy", None)
    if (old != new or old_audio != new_audio or target is None
            or not math.isfinite(target) or not 0 < target < 1
            or policy != "reduce-common-gain-only-on-overflow"):
        raise ValueError("Production recovery permits only the common overflow gain policy")


@contextlib.contextmanager
def parent_read_lock(parent):
    with (parent / "execution.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def completed_production_files(parent, cfg, calibration):
    from generate import production_plan
    planned = production_plan(cfg)
    if read(parent / "production/plan.json") != planned:
        raise ValueError("Parent production plan differs from the deterministic current plan")
    targets = planned["targets"]
    accumulated = {t: 0.0 for t in cfg["overlap_targets"]}
    per_target = cfg["full_mixture_seconds"] / len(accumulated)
    paths, completed, gap = set(), [], False
    for index, target in enumerate(targets):
        base = parent / "production" / f"meeting-{index:04d}"
        finished = sorted(base.glob("attempt-*/meeting.json"))
        if len(finished) > 1:
            raise ValueError("Ambiguous completed parent meeting")
        if not finished:
            if accumulated[target] < per_target:
                gap = True
            continue
        if gap or accumulated[target] >= per_target:
            raise ValueError("Parent meetings do not form a valid sequential production prefix")
        meeting_path = finished[0]
        meeting = read(meeting_path)
        profile = calibration["targets"][str(target)]
        remaining = min(cfg["meeting_seconds"], per_target - accumulated[target])
        if (meeting["seed"] != cfg["seed"] + 10000 + index
                or meeting["target_overlap"] != target or meeting["config"]["duration"] != remaining
                or meeting["config"]["boost_overlap_factor"] != profile["boost"]
                or meeting["config"]["hmm_params"] != profile["hmm_params"]):
            raise ValueError("Completed parent meeting differs from its calibrated plan")
        verify_seal(meeting_path.parent, meeting["files"])
        paths.update(str((meeting_path.parent / name).relative_to(parent)) for name in meeting["files"])
        paths.add(str(meeting_path.relative_to(parent)))
        completed.append(str(meeting_path.relative_to(parent)))
        accumulated[target] += meeting["actual_overlap"]["mixture_seconds"]
    return paths, dict(plan=planned, completed=completed, accumulated_seconds=accumulated)


def inherit_calibration(run, parent, approval, prepared_only=False, production_only=False):
    """Use an initialized fresh run; never mutate the failed parent run.

    Default mode permits only appending calibration profiles and inherits all
    four technical prerequisite stages. Prepared-only mode permits changing
    segmentation, inherits acquisition/alignment only, and checks their adapter
    helper functions against the parent source. Smoke/inference must rerun.
    Approval stays attached to the parent; the child needs its own review hash.
    """
    parent, run = Path(parent).resolve(), Path(run).resolve()
    runs = Path("/kaggle/working/persian-acoustic-phase1/runs").resolve()
    if parent == run or parent.parent != runs or run.parent != runs:
        raise ValueError("Calibration inheritance requires distinct canonical run directories")
    with parent_read_lock(parent), stage(run, "inheritance") as execute:
        if not execute:
            return
        if any((run / f"{name}-started.json").exists() or (run / f"{name}-completed.json").exists()
               for name in ("audit", "acquisition", "alignment", "simulation", "inference", "calibration", "production")):
            raise ValueError("Use a freshly initialized child run before any stage executes")
        gate = read(parent / "five-gates.json")
        value = read(approval)
        if (not gate["all_passed"] or value.get("decision") != "approve-four-hour-generation"
                or value.get("run") != str(parent)
                or value.get("five_gates_sha256") != sha256(parent / "five-gates.json")
                or not value.get("reviewer") or not value.get("reviewed_at")):
            raise ValueError("Parent requires its exact five-gate user approval")
        if production_only:
            if (not (parent / "production-started.json").exists()
                    or (parent / "production-completed.json").exists()
                    or not list(parent.glob("production-failure-*.json"))):
                raise ValueError("Production recovery requires a failed unfinished production run")
            if read(parent / "production/approval.json") != value:
                raise ValueError("Parent production approval differs from its reviewed approval")
        elif (parent / "production-started.json").exists():
            raise ValueError("Recovery is only for calibration failure before production")
        verify_seal(parent, gate["files"])
        old, new = read(parent / "config.json"), read(run / "config.json")
        if production_only:
            production_extension(old, new)
            prior_profiles, prior_cal = [], {}
        elif prepared_only:
            prepared_extension(old, new)
            prior_profiles, prior_cal = [], {}
        else:
            prior_profiles, prior_cal = calibration_extension(old, new)
        # These changes implement recovery/configuration only. Any change in
        # preprocessing, simulator, alignment, diagnostics or protected runtime
        # invalidates reuse and requires the normal prerequisite stages.
        allowed = {"README.md", "configs/persian_acoustic/phase1.json",
                   "scripts/persian_acoustic/generate.py", "scripts/persian_acoustic/run.py",
                   "scripts/persian_acoustic/inherit.py", "tests/test_persian_acoustic.py"}
        if prepared_only:
            allowed.update({"src/streaming_asr/simulation/segments.py", "src/streaming_asr/simulation/fastmss.py"})
        if production_only:
            allowed.update({"src/streaming_asr/simulation/amplitude.py", "src/streaming_asr/simulation/fastmss.py"})
        previous = read(parent / "implementation-lock.json")
        commit = read(parent / "audit.json")["repository"]["commit"]
        original_config = subprocess.check_output([
            "git", "-C", str(ROOT), "show", f"{commit}:configs/persian_acoustic/phase1.json"])
        if (hashlib.sha256(original_config).hexdigest() != previous["configs/persian_acoustic/phase1.json"]
                or json.loads(original_config) != read(parent / "config.json")):
            raise ValueError("Parent configuration differs from its sealed implementation snapshot")
        current = implementation_files()
        if prepared_only or production_only:
            adapter = "src/streaming_asr/simulation/fastmss.py"
            original_adapter = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{commit}:{adapter}"])
            if hashlib.sha256(original_adapter).hexdigest() != previous[adapter]:
                raise ValueError("Parent adapter does not match its sealed source snapshot")
            def prerequisite_functions(source):
                tree = ast.parse(source)
                return {n.name: ast.dump(n, include_attributes=False) for n in tree.body
                        if isinstance(n, ast.FunctionDef) and n.name in {"sha256", "validate_audio", "source_cutset"}}
            before = prerequisite_functions(original_adapter)
            after = prerequisite_functions((ROOT / adapter).read_text())
            if len(before) != 3 or before != after:
                raise ValueError("Source preparation contract changed; cannot inherit alignment")
            if production_only:
                def layout_prefix(source):
                    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "simulate")
                    prefix = []
                    for statement in function.body:
                        prefix.append(ast.dump(statement, include_attributes=False))
                        if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Tuple):
                            if [getattr(n, "id", None) for n in statement.targets[0].elts] == ["wave", "sr"]:
                                return prefix
                    raise ValueError("Cannot establish simulator layout boundary")
                if layout_prefix(original_adapter) != layout_prefix((ROOT / adapter).read_text()):
                    raise ValueError("Simulator scheduling changed; cannot reuse overlap calibration")
        changed = {p for p in set(previous) | set(current) if previous.get(p) != current.get(p)}
        if changed - allowed:
            raise ValueError("Prerequisite implementation changed; inheritance rejected: " + ", ".join(sorted(changed - allowed)))
        if not (parent / "calibration/report.json").is_file():
            raise ValueError("Parent calibration report missing")
        report = read(parent / "calibration/report.json")
        if production_only:
            if not report["acceptable"]:
                raise ValueError("Production recovery requires successful calibration and validation")
        elif report["acceptable"] or (not prepared_only and len(report["trials"]) != len(prior_profiles)):
            raise ValueError("Recovery requires all original trials from failed calibration")
        paths = set()
        stages = {}
        names = ("acquisition", "alignment") if prepared_only else ("acquisition", "alignment", "simulation", "inference")
        if production_only:
            names += ("calibration",)
        for name in names:
            receipt = read(parent / f"{name}-completed.json")
            if receipt["status"] != "passed":
                raise ValueError("Parent prerequisite did not pass")
            verify_seal(parent, receipt["files"])
            stages[name] = receipt
            paths.update(receipt["files"])
        # Validate each candidate's sealed audio/metadata. Recompute summary
        # ratios in the child rather than trusting old aggregate percentages.
        trial_files = {}
        for index in range(len(prior_profiles)):
            for replicate in range(prior_cal["samples_per_factor"]):
                name = f"calibration/profile-{index}-{replicate}/meeting.json"
                meeting = read(parent / name)
                expected = prior_profiles[index]
                if (meeting["seed"] != old["seed"] + replicate
                        or meeting["config"]["duration"] != prior_cal["seconds"]
                        or meeting["config"]["boost_overlap_factor"] != expected["boost"]
                        or meeting["config"]["hmm_params"] != expected["hmm_params"]):
                    raise ValueError("Parent calibration meeting differs from declared profile")
                verify_seal((parent / name).parent, meeting["files"])
                names = {str((Path(name).parent / p)) for p in meeting["files"]} | {name}
                trial_files.update({p: sha256(parent / p) for p in names})
        paths.update(trial_files)
        production = None
        if production_only:
            production_paths, production = completed_production_files(parent, new, report)
            paths.update(production_paths)
        for name in paths:
            source = (parent / name).resolve()
            target = (run / name).resolve()
            if not source.is_relative_to(parent) or not target.is_relative_to(run) or target.exists():
                raise ValueError("Inherited artifact escapes run or collides with existing file")
        budget(run, sum((parent / p).stat().st_size for p in paths))
        for name in sorted(paths):
            target = run / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(parent / name, target)
            if sha256(target) != sha256(parent / name):
                raise ValueError("Inherited copy integrity mismatch")
        write(run / "parent-approval.json", value)
        write(run / "parent-five-gates.json", gate)
        write(run / "parent-calibration-report.json", report)
        if production is not None:
            write(run / "parent-production.json", production)
        for name, receipt in stages.items():
            details = {k: v for k, v in receipt.items() if k not in {"status", "files"}}
            details["inherited_from"] = str(parent)
            complete(run, name, details, [run / p for p in receipt["files"]])
        reuse = dict(parent=str(parent), profiles=prior_profiles,
                     parent_config_sha256=sha256(parent / "config.json"),
                     parent_approval_sha256=sha256(approval),
                     files=seal(run, [run / p for p in trial_files]),
                     note="Prerequisite receipts inherited; audit reruns; no new API/audio/model execution; old absolute source references remain in preserved parent")
        reuse_name = "production-reuse.json" if production_only else "prepared-reuse.json" if prepared_only else "calibration-reuse.json"
        if production is not None:
            reuse["completed_meetings"] = len(production["completed"])
            reuse["calibration_inherited"] = True
            reuse["files"] = seal(run, [run / p for p in production_paths])
            reuse["note"] = "Valid meetings/calibration inherited unchanged; only failed/pending meetings use common overflow attenuation; parent absolute paths remain required"
        write(run / reuse_name, reuse)
        complete(run, "inheritance", dict(parent=str(parent), reused_profiles=len(prior_profiles),
                 mode="production" if production_only else "prepared-only" if prepared_only else "append-calibration"),
                 [run / p for p in paths] + [run / reuse_name, run / "parent-approval.json",
                  run / "parent-five-gates.json", run / "parent-calibration-report.json"] +
                 ([run / "parent-production.json"] if production is not None else []))
        if production is not None:
            print(f"Inherited {len(stages)} prerequisite gates including successful calibration; fresh audit/review required")
            print(f"Preserved {len(production['completed'])} completed production meetings; incomplete attempts remain in parent")
        else:
            print(f"Inherited {len(stages)} prerequisite gates and {len(prior_profiles)} calibration profiles; fresh audit/review required")
