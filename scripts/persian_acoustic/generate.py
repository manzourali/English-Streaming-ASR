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
    cfg = read(run / "config.json")
    if cfg["generation"].get("maximum_segment_seconds") is not None:
        from streaming_asr.simulation.segments import segmented_cutset
        return rows, segmented_cutset(rows, cfg["generation"]["maximum_segment_seconds"],
                                      cfg["generation"]["speech_padding_seconds"])
    return rows, source_cutset(rows, speech_padding_seconds=cfg["generation"]["speech_padding_seconds"])


def calibration(run):
    with stage(run, "calibration") as execute:
        if not execute:
            return
        cfg = read(run / "config.json")
        rows, cuts = sources(run)
        folder = run / "calibration"
        reuse_path = run / "calibration-reuse.json"
        reuse = read(reuse_path) if reuse_path.exists() else None
        if reuse is not None:
            inheritance = read(run / "inheritance-completed.json")
            verify_seal(run, inheritance["files"])
            verify_seal(run, reuse["files"])
            if cfg["calibration"]["profiles"][:len(reuse["profiles"])] != reuse["profiles"]:
                raise ValueError("Reused calibration profiles changed")
        folder.mkdir(exist_ok=reuse is not None)
        trials = []
        duration = cfg["calibration"]["seconds"]
        if duration != cfg["meeting_seconds"] or not 1 <= len(cfg["calibration"]["profiles"]) <= 12:
            raise ValueError("Calibration must be bounded and match production meeting duration")
        for index, profile in enumerate(cfg["calibration"]["profiles"]):
            values, overlap_seconds, mixture_seconds = [], 0.0, 0.0
            for replicate in range(cfg["calibration"]["samples_per_factor"]):
                budget(run, int((duration + 24) * 16000 * 4 * 6))
                candidate = folder / f"profile-{index}-{replicate}"
                if reuse is not None and index < len(reuse["profiles"]):
                    meeting = read(candidate / "meeting.json")
                    verify_seal(candidate, meeting["files"])
                else:
                    meeting = simulate(cuts, rows, candidate,
                        seed=cfg["seed"] + replicate, duration=duration,
                        target_overlap=0.0, boost_overlap_factor=profile["boost"],
                        hmm_params=profile["hmm_params"], speakers=2,
                        overflow_peak_target=cfg.get("audio", {}).get("overflow_peak_target", 0.99))
                values.append(meeting["actual_overlap"]["overlap_timeline_ratio"])
                overlap_seconds += meeting["actual_overlap"]["overlap_seconds"]
                mixture_seconds += meeting["actual_overlap"]["mixture_seconds"]
            trials.append(dict(**profile, realized_ratios=values, mean=overlap_seconds / mixture_seconds,
                               mixture_seconds=mixture_seconds, overlap_seconds=overlap_seconds))
            print(f"Calibration profile {index + 1}: boost={profile['boost']}, "
                  f"beta_ir={profile['hmm_params']['beta_ir']}, word overlap={trials[-1]['mean']:.2%}", flush=True)
        targets = {str(target): min(trials, key=lambda x: abs(x["mean"] - target))
                   for target in cfg["overlap_targets"]}
        coverage = all(abs(t["mean"] - float(k)) <= cfg["calibration"]["max_target_error"]
                       for k, t in targets.items())
        # Selection and validation use different seeds. Validation also uses
        # production-length meetings; never tune on production outcomes.
        validation = {}
        for index, (target, profile) in enumerate(targets.items() if coverage else []):
            budget(run, int((duration + 24) * 16000 * 4 * 6))
            meeting = simulate(cuts, rows, folder / f"validation-{index}",
                seed=cfg["seed"] + 1000 + index, duration=duration,
                target_overlap=float(target), boost_overlap_factor=profile["boost"],
                hmm_params=profile["hmm_params"], speakers=2,
                overflow_peak_target=cfg.get("audio", {}).get("overflow_peak_target", 0.99))
            ratio = meeting["actual_overlap"]["overlap_timeline_ratio"]
            validation[target] = dict(realized_ratio=ratio, absolute_target_error=abs(ratio - float(target)))
        report = dict(trials=trials, targets=targets, validation=validation,
                      source_view=cfg["generation"], reused_profiles=len(reuse["profiles"]) if reuse else 0,
                      max_target_error=cfg["calibration"]["max_target_error"],
                      acceptable=coverage and len(validation) == len(targets) and
                                 all(v["absolute_target_error"] <= cfg["calibration"]["max_target_error"]
                                     for v in validation.values()),
                      note="Duration-weighted calibration and disjoint-seed validation, both at production meeting length; finite-sample error remains")
        write(folder / "report.json", report)
        # Preserve failed calibration evidence and stop. Adjusting the config
        # creates a fresh versioned run, never edits existing trial outcomes.
        if not report["acceptable"]:
            raise ValueError("Calibration/validation does not cover all four word-overlap targets; inspect calibration/report.json")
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
                               boost_overlap_factor=boosts[index % len(boosts)], speakers=2,
                               overflow_peak_target=cfg.get("audio", {}).get("overflow_peak_target", 0.99))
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


def production_plan(cfg):
    count = math.ceil(cfg["full_mixture_seconds"] / cfg["meeting_seconds"] / len(cfg["overlap_targets"]))
    plan = list(cfg["overlap_targets"]) * count
    random.Random(cfg["seed"]).shuffle(plan)
    estimate = int(len(plan) * (cfg["meeting_seconds"] + 12) * 16000 * 12 * 1.2
                   + (cfg["meeting_seconds"] + 12) * 16000 * 6)
    return dict(targets=plan, estimated_bytes=estimate, planned_meetings=len(plan), seed=cfg["seed"])


def full(run, approval):
    require_approval(run, approval)
    with stage(run, "production", resumable=True) as execute:
        if not execute:
            return
        if (run / "production-reuse.json").exists():
            verify_seal(run, read(run / "inheritance-completed.json")["files"])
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
        planned = production_plan(cfg)
        plan = planned["targets"]
        # Three final FLOAT streams = 12 bytes/sample. Raw PCM16 files are
        # transient per meeting, not duplicated for the whole four hours.
        estimate = planned["estimated_bytes"]
        already_written = sum(p.stat().st_size for p in (run / "production").rglob("*") if p.is_file())
        budget(run, max(0, estimate - already_written))
        folder = run / "production"
        folder.mkdir(exist_ok=True)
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
                    target_overlap=target, boost_overlap_factor=calibration_report["targets"][str(target)]["boost"],
                    hmm_params=calibration_report["targets"][str(target)]["hmm_params"], speakers=2,
                    overflow_peak_target=cfg["audio"].get("overflow_peak_target", 0.99))
                meeting_path = attempt / "meeting.json"
            print(f"Production {index + 1}/{len(plan)}: {'reused' if finished else 'generated'}; "
                  f"target={target:.0%}; measured={meeting['actual_overlap']['overlap_timeline_ratio']:.2%}", flush=True)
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
        if not report["overlap_targets_supported"]:
            raise ValueError("Measured production overlap misses target tolerance; evidence retained in production/report.json")
        complete(run, "production", report, [p for p in folder.rglob("*") if p.is_file()])
