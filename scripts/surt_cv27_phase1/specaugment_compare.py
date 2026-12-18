"""Aggregate paired, fixed-endpoint evidence without importing the training stack."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

from paired_review import changes, edits, keyed, save, sha, summary


def read(path):
    return json.loads(path.read_bytes())


def review(folder, arm, cfg, hashes):
    report = folder / "rnnt-epoch8.json"
    r = read(report)
    index = read(folder / "bundle-index.json")
    identity = r["identity"]
    history = r["history"]
    if (r["status"] != "complete" or r["test_scored"] or not r["full_epoch_complete"]
            or r["collapse_guard"] or r["arm"] != arm or identity["specaugment_arm"] != arm
            or r["policy"] != cfg or identity["source_hashes"] != hashes
            or identity["parent_checkpoint_sha256"] != cfg["checkpoint_sha256"]
            or r["full_train_clips"] != cfg["train_clips"] or r["resume_evidence"]["mismatches"]
            or not r["resume_evidence"]["encoder_optimizer_restored"]
            or not r["resume_evidence"]["head_optimizer_restored"]
            or history[0]["step"] != 71844 or history[0]["validation"]["word_errors"] != 737
            or len(history) != len(r["plan"]) + 1 or r["durable_step"] != r["plan"][-1]["step"]
            or r["durable_step"] != history[-1]["step"] or not r["fbank"]["reused"]
            or sum(e["specaugment_clips"] for e in history[1:]) != (30411 if arm == "B" else 0)
            or not all(e["checkpoint"]["strict_model_reload"] for e in history)
            or not r["recognizer_export"]["strict_single_reload"]
            or not r["recognizer_export"]["strict_surt_recipient_load"]
            or sha(report) != index["report_sha256"]
            or sha(folder / "PRIVATE-rnnt-epoch8-recovery.tar.gz") != index["recovery_sha256"]):
        raise ValueError(f"Arm {arm} does not match the paired protocol. Preserve its files for review.")
    return r


def endpoint(folder, entry, clips):
    path = folder / f"PRIVATE-val-{entry['step']:06}.jsonl"
    rows = keyed(path)
    if rows.keys() != clips.keys():
        raise ValueError("Unexpected validation IDs")
    counts, per_clip = Counter(), {}
    for key, row in rows.items():
        if row["reference"] != clips[key]["text_normalized"]:
            raise ValueError("Unexpected normalized reference")
        score = edits(row["reference"], row["hypothesis"])
        counts.update(score)
        per_clip[key] = score["word_errors"]
    if any(counts[k] != entry["validation"][k] for k in ("word_errors", "reference_words", "exact_matches")):
        raise ValueError("Transcript and score disagree")
    return dict(summary(counts), transcript_sha256=sha(path)), per_clip


def compare(clips, errors, old, new, seed):
    groups = defaultdict(lambda: [0, 0])
    diff = []
    for key, row in clips.items():
        d = errors[new][key] - errors[old][key]
        diff.append(d)
        group = groups[row["speaker_hash"]]
        group[0] += d
        group[1] += len(row["text_normalized"].split())
    units = [groups[k] for k in sorted(groups)]
    if len(units) != 194 or sum(n for _, n in units) != 1577:
        raise ValueError("Unexpected speaker or reference counts")
    rng = random.Random(seed)
    draws = []
    for _ in range(10000):
        sample = rng.choices(units, k=len(units))
        draws.append(100 * sum(d for d, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    return dict(delta_wer_pp=100*sum(diff)/1577, clips=changes(diff),
                speakers=changes(d for d, _ in units), percentile_95_pp=[draws[249], draws[9749]])


def main():
    out = Path(__file__).parent
    a, b = map(Path, sys.argv[1:])
    cfg, hashes = read(out / "rnnt_epoch8.json"), read(out / "trainer-hashes.json")
    first = review(a, "A", cfg, hashes)
    second = review(b, "B", cfg, hashes)
    identity = first["identity"]
    if (dict(identity, specaugment_arm="B") != second["identity"] or first["plan"] != second["plan"]
            or first["scorer"] != second["scorer"] or first["parent_policy"] != second["parent_policy"]
            or first["fbank"]["data_sha256"] != second["fbank"]["data_sha256"]
            or first["train_monitor"]["sample_sha256"] != second["train_monitor"]["sample_sha256"]
            or any(x["lr"] != y["lr"] for x, y in zip(first["history"][1:], second["history"][1:], strict=True))):
        raise ValueError("Training conditions differ across arms")
    manifest = a / "PRIVATE-parent/freeze/validation.jsonl"
    if sha(manifest) != identity["validation_sha256"]:
        raise ValueError("Validation identity mismatch")
    clips = keyed(manifest)
    if any(row["split"] != "validation" or not row["speaker_hash"] for row in clips.values()):
        raise ValueError("Expected frozen validation")
    results, errors, arms = {}, {}, {}
    for arm, folder, report in (("A", a, first), ("B", b, second)):
        last = report["history"][-1]
        scores, errors[arm] = endpoint(folder, last, clips)
        results[arm] = scores
        baseline, counts = endpoint(folder, report["history"][0], clips)
        if baseline["transcript_sha256"] != cfg["baseline_transcript_sha256"]:
            raise ValueError("Epoch 7 transcript drift")
        results["parent"], errors["parent"] = baseline, counts
        arms[arm] = dict(attempt=report["attempt"], bundle_index=read(folder / "bundle-index.json"),
                         selected_step=report["selected_step"], selected_parent=report["selected_parent"],
                         best_new_step=report["best_new_step"], export=report["recognizer_export"],
                         final_checkpoint=last["checkpoint"], elapsed_seconds=report["elapsed_seconds"],
                         peak_gpu_allocated_bytes=report["peak_gpu_allocated_bytes"],
                         resume_attempt=report["resume_attempt"], resume_evidence=report["resume_evidence"],
                         history=[dict(step=e["step"], validation=e["validation"],
                                       train_monitor=report["train_monitor"]["by_step"][str(e["step"])]["train"],
                                       train_loss=e.get("train_loss_per_clip"), lr=e.get("lr"),
                                       train_seconds=e.get("train_seconds"), masked=e.get("specaugment_clips"))
                                  for e in report["history"]])
        print(f"{arm} final | {scores['word_errors']}/1577 | WER {scores['wer']:.2%} | selected {report['selected_step']}")
    pairs = [("A", "B"), ("parent", "A"), ("parent", "B")]
    deltas = {f"{new}_minus_{old}": compare(clips, errors, old, new, identity["seed"]) for old, new in pairs}
    print("Final B minus A", deltas["B_minus_A"])
    path = out / "specaugment-ab.json"
    save(path, dict(policy=cfg, arms=arms, plan=first["plan"], results=results, comparisons=deltas,
                    shared_identity={k:v for k,v in identity.items() if k != "specaugment_arm"},
                    scorer=first["scorer"], test_scored=False, resamples=10000, seed=identity["seed"],
                    comparison_sources={p.name: sha(p) for p in out.glob("*.py")},
                    limitation="One seed, reused validation. Speaker bootstrap does not measure training variance."))
    print("Share only the aggregate report", path)


if __name__ == "__main__":
    main()
