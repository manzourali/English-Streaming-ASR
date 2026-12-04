"""Calibration, one smoke meeting, and separately reviewed full generation."""
from collections import Counter
import math
from pathlib import Path
import random
import time

from common import budget, complete, read, seal, sha256, stage, verify_seal, write
from streaming_asr.simulation.fastmss import simulate, source_cutset


def sources(run):
    gate = read(run / "alignment-completed.json")
    verify_seal(run, gate["files"])
    rows = read(run / "alignment/accepted.json")
    return rows, source_cutset(rows)


def calibration(run):
    with stage(run, "calibration") as execute:
        if not execute:
            return
        cfg = read(run / "config.json")
        rows, cuts = sources(run)
        folder = run / "calibration"
        folder.mkdir()
        trials = []
        duration = cfg["calibration"]["seconds"]
        for index, boost in enumerate(cfg["calibration"]["boost_factors"]):
            values = []
            for replicate in range(cfg["calibration"]["samples_per_factor"]):
                budget(run, int((duration + 24) * 16000 * 4 * 6))
                meeting = simulate(cuts, rows, folder / f"boost-{index}-{replicate}",
                    seed=cfg["seed"] + replicate, duration=duration,
                    target_overlap=0.0, boost_overlap_factor=boost, speakers=2)
                values.append(meeting["actual_overlap"]["overlap_timeline_ratio"])
            trials.append(dict(boost=boost, realized_ratios=values, mean=sum(values) / len(values)))
        targets = {str(target): min(trials, key=lambda x: abs(x["mean"] - target))
                   for target in cfg["overlap_targets"]}
        report = dict(trials=trials, targets=targets,
                      max_target_error=cfg["calibration"]["max_target_error"],
                      acceptable=all(abs(t["mean"] - float(k)) <= cfg["calibration"]["max_target_error"]
                                     for k, t in targets.items()),
                      note="Calibration samples are separate from production; short-sample sampling error remains")
        write(folder / "report.json", report)
        # Preserve failed calibration evidence and stop. Adjusting the config
        # creates a fresh versioned run, never edits existing trial outcomes.
        if not report["acceptable"]:
            raise ValueError("Calibration does not cover all four requested target levels within configured tolerance")
        complete(run, "calibration", report, [p for p in folder.rglob("*") if p.is_file()])


def smoke(run):
    with stage(run, "simulation") as execute:
        if not execute:
            return
        cfg = read(run / "config.json")
        rows, cuts = sources(run)
        # A nominal overlap target is not a guarantee for a short stochastic
        # meeting. Keep a bounded, predeclared search, including zero-overlap
        # candidates as evidence. This is a compatibility smoke, not calibration
        # or an unbiased estimate of the simulator's overlap distribution.
        search = cfg["smoke_search"]
        attempts = search["maximum_attempts"]
        boosts = search["boost_factors"]
        if not isinstance(attempts, int) or not 1 <= attempts <= 8 or not boosts:
            raise ValueError("Invalid bounded smoke search configuration")
        folder = run / "smoke"
        folder.mkdir()
        trials, selected, receipt = [], None, None
        for index in range(attempts):
            budget(run, int((cfg["smoke_seconds"] + 24) * 16000 * 4 * 6))
            candidate = folder / f"attempt-{index + 1:02d}"
            receipt = simulate(cuts, rows, candidate, seed=cfg["seed"] + index,
                               duration=cfg["smoke_seconds"], target_overlap=0.2,
                               boost_overlap_factor=boosts[index % len(boosts)], speakers=2)
            overlap = receipt["actual_overlap"]
            trial = dict(meeting=str((candidate / "meeting.json").relative_to(run)),
                         seed=receipt["seed"], boost=boosts[index % len(boosts)],
                         actual_overlap=overlap, accepted=overlap["overlap_seconds"] > 0)
            trials.append(trial)
            write(folder / f"attempt-{index + 1:02d}.json", trial)
            print(f"Smoke attempt {index + 1}/{attempts}: "
                  f"word overlap={overlap['overlap_seconds']:.6f}s; accepted={trial['accepted']}", flush=True)
            if trial["accepted"]:
                selected = trial["meeting"]
                break
        write(folder / "search.json", dict(trials=trials, selected=selected,
              maximum_attempts=attempts, selection="first candidate with positive measured word-level overlap",
              limitation="selection-biased compatibility sample; nominal 20% target is not calibrated"))
        if selected is None:
            raise ValueError(f"No measured word-level overlap in {attempts} bounded smoke attempts; inspect smoke/search.json")
        complete(run, "simulation", dict(meeting=selected, actual_overlap=receipt["actual_overlap"],
                 attempts=len(trials), search="smoke/search.json"),
                 [p for p in folder.rglob("*") if p.is_file()])


def require_approval(run, approval):
    gates = read(run / "five-gates.json")
    verify_seal(run, gates["files"])
    if not gates["all_passed"]:
        raise ValueError("All five gates must pass before production approval")
    value = read(approval)
    if (value.get("decision") != "approve-four-hour-generation" or
            value.get("five_gates_sha256") != sha256(run / "five-gates.json") or
            value.get("run") != str(run.resolve()) or
            not value.get("reviewer") or not value.get("reviewed_at")):
        raise ValueError("Explicit user review receipt must reference these exact five gates")
    return value


def full(run, approval):
    require_approval(run, approval)
    with stage(run, "production", resumable=True) as execute:
        if not execute:
            return
        cfg = read(run / "config.json")
        if cfg["speakers_per_meeting"] != 2:
            raise ValueError("This pilot requires exactly TWO speakers per meeting")
        calibration_gate = read(run / "calibration-completed.json")
        verify_seal(run, calibration_gate["files"])
        calibration_report = read(run / "calibration/report.json")
        if not calibration_report["acceptable"]:
            raise ValueError("Overlap calibration failed")
        rows, cuts = sources(run)
        targets = cfg["overlap_targets"]
        count = math.ceil(cfg["full_mixture_seconds"] / cfg["meeting_seconds"] / len(targets))
        plan = list(targets) * count
        random.Random(cfg["seed"]).shuffle(plan)
        # Three final FLOAT streams = 12 bytes/sample. Raw PCM16 files are
        # transient per meeting, not duplicated for the whole four hours.
        estimate = int(len(plan) * (cfg["meeting_seconds"] + 12) * 16000 * 12 * 1.2
                       + (cfg["meeting_seconds"] + 12) * 16000 * 6)
        already_written = sum(p.stat().st_size for p in (run / "production").rglob("*") if p.is_file())
        budget(run, max(0, estimate - already_written))
        folder = run / "production"
        folder.mkdir(exist_ok=True)
        planned = dict(targets=plan, estimated_bytes=estimate, planned_meetings=len(plan), seed=cfg["seed"])
        if (folder / "plan.json").exists():
            if read(folder / "plan.json") != planned or read(folder / "approval.json") != read(approval):
                raise ValueError("Production resume plan/review changed")
        else:
            write(folder / "approval.json", read(approval))
            write(folder / "plan.json", planned)
        meetings, usage = [], Counter()
        accumulated = {target: 0.0 for target in targets}
        per_target = cfg["full_mixture_seconds"] / len(targets)
        for index, target in enumerate(plan):
            if accumulated[target] >= per_target:
                continue
            remaining = min(cfg["meeting_seconds"], per_target - accumulated[target])
            # A completed meeting is an independent resume unit. Interrupted
            # attempts are retained; only a new attempt gets regenerated.
            base = folder / f"meeting-{index:04d}"
            base.mkdir(exist_ok=True)
            finished = sorted(base.glob("attempt-*/meeting.json"))
            if len(finished) > 1:
                raise ValueError("Ambiguous completed production meeting attempts")
            if finished:
                meeting_path = finished[0]
                meeting = read(meeting_path)
                verify_seal(meeting_path.parent, meeting["files"])
                if (meeting["seed"] != cfg["seed"] + 10000 + index or meeting["target_overlap"] != target
                        or meeting["config"]["duration"] != remaining):
                    raise ValueError("Resumed meeting differs from deterministic plan")
            else:
                attempt = base / f"attempt-{time.time_ns()}"
                budget(run, int((remaining + 12) * 16000 * 18 * 1.2))
                meeting = simulate(cuts, rows, attempt,
                    seed=cfg["seed"] + 10000 + index, duration=remaining,
                    target_overlap=target, boost_overlap_factor=calibration_report["targets"][str(target)]["boost"], speakers=2)
                meeting_path = attempt / "meeting.json"
            usage.update(meeting["source_usage"])
            accumulated[target] += meeting["actual_overlap"]["mixture_seconds"]
            meetings.append(dict(path=str(meeting_path.relative_to(run)),
                                 target=target, actual=meeting["actual_overlap"]))
        total = sum(m["actual"]["mixture_seconds"] for m in meetings)
        groups = {}
        for target in targets:
            group = [m for m in meetings if m["target"] == target]
            seconds = sum(m["actual"]["mixture_seconds"] for m in group)
            overlap = sum(m["actual"]["overlap_seconds"] for m in group)
            groups[str(target)] = dict(meetings=len(group), mixture_seconds=seconds,
                                       realized_overlap_timeline_ratio=overlap / seconds,
                                       absolute_target_error=abs(overlap / seconds - target))
        report = dict(meetings=meetings, total_mixture_seconds=total,
                      requested_mixture_seconds=cfg["full_mixture_seconds"],
                      duration_note="Per-target duration accumulation stops at 3600s; final complete utterance may overshoot each target by <=12s",
                      overlap_distribution=groups, source_usage=dict(usage),
                      unique_source_clips=len(usage), source_placements=sum(usage.values()),
                      unique_source_seconds=sum(r["decoded_source_seconds"] for r in rows),
                      source_repetition_disclosed=True,
                      overlap_targets_supported=all(g["absolute_target_error"] <= cfg["calibration"]["max_target_error"] for g in groups.values()))
        write(folder / "report.json", report)
        complete(run, "production", report, [p for p in folder.rglob("*") if p.is_file()])
