"""One private expanded CV27 pass, anchored to the reviewed epoch-7 control."""
from pathlib import Path
import time

from corpus import KEYS, DATASET
from fit import Frontend, load_state
from phase_common import FA_PIN, normalize_text, read, rows, sha, verify, write, write_rows
from recognition import strict
from rnnt_fbank import available, frames
from rnnt_transfer import checkpoint_path
from speed_review import fixed_panel, score_panel

REPORT = "rnnt-expanded.json"
REVIEW = "expanded-review.json"
BUNDLE = "PRIVATE-expanded-recovery.tar.gz"


def stats(records):
    return dict(clips=len(records), speakers=len({r["speaker_hash"] for r in records}),
                hours=sum(r["duration_seconds"] for r in records)/3600,
                label_tokens=sum(len(r["labels"]) for r in records),
                unknown_tokens=sum(r["unknown"] for r in records))


def cohort(args, spec, original, validation, sp):
    cfg = spec["expansion"]
    audit = read(verify(args.candidate_dir / "validated-candidates.json", cfg["candidate_report_sha256"]))
    kept = audit["retained"]
    if (audit["attempt"] != cfg["candidate_attempt"] or audit["status"] != "candidates_only"
            or audit["test_scored"] or audit["optimizer_updates"] or audit["tokenizer"] != FA_PIN
            or audit["official_waveforms_checked"] != 51921 or audit["official_waveform_failures"]
            or audit["exclusions"] or audit["manifest_sha256"] != cfg["candidate_manifest_sha256"]
            or audit["config"]["release"]["archive_sha256"] != DATASET["archive_sha256"]):
        raise ValueError("Unexpected Cell 33C evidence")
    extra = rows(verify(args.candidate_dir / "PRIVATE-candidates.jsonl", audit["manifest_sha256"]))
    known = {r["text_normalized"] for r in original}
    added = {r["text_normalized"] for r in extra}
    if not added <= known or len(added) != kept["distinct_references"]:
        raise ValueError("Added prompts differ from the official training vocabulary source")
    for key in KEYS:
        values = {r[key] for r in extra}
        if (not all(values) or values.intersection(r[key] for r in original + validation)
                or (key != "speaker_hash" and len(values) != len(extra))):
            raise ValueError(f"Unexpected duplicate or overlap by {key}")
    for r in extra:
        ids = r["labels"]
        text = normalize_text(r["text_original"])
        if (r["split"] != "train_candidate" or r["origin"] != "validated.tsv" or r["exclusion"]
                or not text or text != r["text_normalized"] or not ids or sp.encode(text, out_type=int) != ids
                or any(not 2 <= i < sp.vocab_size() for i in ids) or ids.count(2) != r["unknown"]
                or not 0 < r["duration_seconds"] <= spec["max_batch_seconds"]
                or len(ids) > ((frames(r)-7)//2+1)//2):
            raise ValueError("Invalid candidate provenance, BPE target or frame capacity")
    expanded = original + [dict(r, split="train") for r in extra]
    combined, new = stats(expanded), stats(extra)
    if (any(new[k] != kept[k] for k in ("clips", "speakers", "label_tokens", "unknown_tokens"))
            or abs(new["hours"]-kept["decoded_hours"]) > 1e-8
            or (combined["clips"], combined["speakers"]) != (cfg["combined_clips"], cfg["combined_speakers"])):
        raise ValueError("Expanded training totals differ from the reviewed inputs")
    path = args.out / "PRIVATE-expanded.jsonl"
    write_rows(path, expanded)
    print(f"Verified inputs | {len(extra)} additional clips | {new['unknown_tokens']}/{new['label_tokens']} unknown tokens", flush=True)
    return expanded, dict(official=stats(original), added=kept, combined=combined,
                          manifest_sha256=sha(path), limitations=audit["limitations"])


def prepare(args, spec, prior, parent, train, validation, sources, copy_verified):
    cfg = spec["expansion"]
    number = args.expanded_epoch
    control = read(verify(args.rnnt / "rnnt-epoch8.json", cfg["control_report_sha256"]))
    dev = read(verify(args.dev_dir / "dev-review.json", cfg["dev_report_sha256"]))
    if (control["attempt"] != cfg["control_attempt"] or dev["attempt"] != cfg["dev_attempt"]
            or control["arm"] != "A" or control["identity"]["parent_checkpoint_sha256"] != spec["checkpoint_sha256"]
            or control["history"][-1]["checkpoint"]["sha256"] != dev["checkpoints"]["A_final"]["sha256"]
            or control["parent_policy"] != prior["parent_policy"] or dev["scorer"] != prior["scorer"]
            or dev["test_scored"] or dev["tokenizer_sha256"] != FA_PIN["sha256"]
            or dev["checkpoints"]["A_final"]["step"] != cfg["matched_step"]):
        raise ValueError("Control or development protocol changed")
    panel, saved = fixed_panel(args.dev_dir, dev, cfg, train, validation)
    held = {r["text_normalized"] for r in panel + validation}
    if any(r["text_normalized"] in held for r in train[spec["train_clips"]:]):
        raise ValueError("Unexpected shared prompt with a held-out panel")
    spec.update(expanded_epoch=number, train_clips=len(train), official_train_sha256=spec["full_train_sha256"],
                full_train_sha256=sha(args.out / "PRIVATE-expanded.jsonl"))
    if number == 1:
        spec["control_boundaries"] = [p["step"] for p in control["plan"]]
    else:
        folder = args.previous_dir
        index = read(folder / "bundle-index.json")
        previous = read(verify(folder / REPORT, index["report_sha256"]))
        review = read(folder / REVIEW)
        last, pins = previous["history"][-1], previous["identity"]
        if (previous["status"] != "complete" or not previous["full_epoch_complete"]
                or previous["test_scored"] or previous["collapse_guard"] or review["test_scored"]
                or review["training"] != index or review["attempt"] != previous["attempt"]
                or review["final_sha256"] != last["checkpoint"]["sha256"]
                or previous["durable_step"] != last["step"] or last["cumulative_clips"] != len(train)
                or pins["expanded_epoch"] != number-1 or pins["train_sha256"] != spec["full_train_sha256"]
                or previous["parent_policy"] != prior["parent_policy"]
                or pins["source_hashes"] != {p.name: sha(p) for p in sources}
                or any(pins[k] != prior["identity"][k] for k in (
                    "project_sha", "icefall_sha", "tokenizer_sha256", "validation_sha256", "seed", "versions", "precision"))):
            raise ValueError("Expected the completed immediately preceding expanded pass")
        for key in ("sampler_epoch", "head_epoch", "encoder_epoch"):
            spec[key] += number-1
            if previous["policy"][key] + 1 != spec[key]:
                raise ValueError(f"Discontinuous {key}")
        checkpoint = checkpoint_path(folder, last)
        copy_verified(checkpoint, parent / checkpoint.name, last["checkpoint"]["sha256"])
        copy_verified(folder / REPORT, parent / REPORT, index["report_sha256"])
        spec.update(attempt=previous["attempt"], start_step=last["step"], previous_interval=last["interval"],
                    report_sha256=index["report_sha256"], checkpoint_sha256=last["checkpoint"]["sha256"])
        for key in ("best_step", "best_checkpoint_sha256", "baseline_transcript_sha256",
                    "previous_runner_sha256", "previous_config_sha256"):
            spec.pop(key)
        prior = previous
    return prior, (dev, panel, saved, control)


def audio(args, report, train, validation, panel):
    from pilot_output_audit import audit_clip_root
    cfg = report["policy"]["expansion"]
    records = train + validation + panel[1]
    # Reuse a complete private extraction across passes. Never modify a prior attempt.
    cache = args.clips
    for folder in (args.resume_dir, args.previous_dir):
        if folder is not None:
            candidate = folder / "PRIVATE-clips"
            if not candidate.is_dir() and (folder / "run.json").is_file():
                candidate = Path(read(folder / "run.json")["clip_root"])
            if candidate.is_dir() and all((candidate / r["source_id"]).is_file() for r in records):
                cache = candidate
                break
    reserve = report["policy"]["min_free_bytes"]
    if available(args.out, cfg["working_bytes"]) < reserve + (0 if cache != args.clips else 3*2**30):
        raise OSError("Insufficient output quota. Mount the prior outputs in a fresh session.")
    print("Checking the clip cache and mounted archive for expanded training", flush=True)
    clips, report["clips_restored"] = audit_clip_root(cache, args.archive, args.out, records)
    if available(args.out, cfg["working_bytes"]) < reserve:
        raise OSError("Need 4 GiB after audio staging")
    return clips, Frontend(clips)


def review(out, report, model, recipe, frontend, sp, panel, deadline, set_counts, start):
    dev, clips, saved, control = panel
    spec = report["policy"]
    matched = spec["expansion"]["matched_step"]
    results = {}
    for entry in report["history"][1:]:
        step = entry["step"]
        if step not in (matched, report["durable_step"]):
            continue
        if step == matched and entry["lr"] != control["history"][-1]["lr"]:
            raise ValueError("Learning rates differ at matched update count")
        state = load_state(checkpoint_path(out, entry), report["identity"])
        strict(model, state["model"])
        del state
        set_counts(model, step, spec)
        scores, deltas, private, elapsed = score_panel(
            model, recipe, frontend, sp, dev, clips, saved, deadline, "expanded", step)
        path = out / f"PRIVATE-expanded-dev-{step:06}.jsonl"
        write_rows(path, private)
        key = "matched" if step == matched else "final"
        results[key] = dict(step=step, sha256=entry["checkpoint"]["sha256"], results=scores,
                            clips_seen=entry["cumulative_clips"], added_clips_seen=entry["cumulative_added_clips"],
                            audio_hours_seen=entry["cumulative_audio_seconds"]/3600,
                            comparisons=deltas, evaluation_seconds=elapsed, predictions_sha256=sha(path))
    if "final" not in results or (spec["expanded_epoch"] == 1 and "matched" not in results):
        raise ValueError("Missing development endpoint")
    write(out / REVIEW, dict(attempt=out.name, expanded_epoch=spec["expanded_epoch"], data=dev["data"],
                             training=read(out / "bundle-index.json"), scorer=dev["scorer"], endpoints=results,
                             final_sha256=results["final"]["sha256"], selected_step=report["selected_step"],
                             seed=dev["policy"]["seed"], bootstrap_repeats=dev["policy"]["bootstrap_repeats"],
                             limitations=dev["limitations"] + report["expansion"]["limitations"],
                             elapsed_seconds=time.monotonic()-start, test_scored=False))
    print("Share only expanded-review.json and rnnt-expanded.json from", out, flush=True)
