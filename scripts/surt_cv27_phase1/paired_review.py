"""Read-only comparison of the two reviewed Persian single-talker recognizers."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ATTEMPT = "epoch7.QSRcYn"
REPORT = "a55a2934115e9728849cb6685720a67af3b953a96bd9f4b9d178d434edaa1746"
STEPS = (54852, 71844)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"Missing or mismatched {path.name}. Use the full private Notebook 28 output.")
    return path


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)


def locate(override):
    local = Path("/kaggle/working/surt-cv27-phase1/rnnt-epoch7") / ATTEMPT
    if override:
        return Path(override)
    if (local / "rnnt-epoch7.json").is_file():
        return local
    matches = list(Path("/kaggle/input").glob(f"**/{ATTEMPT}/rnnt-epoch7.json"))
    if len(matches) != 1:
        raise ValueError("Attach the saved Notebook 28 output or set RUN_DIR to the epoch7.QSRcYn folder.")
    return matches[0].parent


def edits(ref, hyp):
    # Unit-cost word alignment with the same tie order as the training report.
    a, b = ref.split(), hyp.split()
    if not a:
        raise ValueError("Empty normalized reference")
    prev = [(j, 0, j, 0) for j in range(len(b) + 1)]
    for i, x in enumerate(a, 1):
        row = [(i, i, 0, 0)]
        for j, y in enumerate(b, 1):
            e, d, ins, s = prev[j - 1]
            diag = (e + (x != y), d, ins, s + (x != y))
            e, d, ins, s = prev[j]
            delete = (e + 1, d + 1, ins, s)
            e, d, ins, s = row[-1]
            insert = (e + 1, d, ins + 1, s)
            row.append(min((diag, delete, insert), key=lambda v: v[0]))
        prev = row
    e, d, ins, s = prev[-1]
    return dict(word_errors=e, deletions=d, insertions=ins, substitutions=s, reference_words=len(a),
                matched_words=len(a)-d-s, exact_matches=int(ref == hyp))


def summary(counts):
    return dict(counts, wer=counts["word_errors"]/counts["reference_words"],
                matched_reference_fraction=counts["matched_words"]/counts["reference_words"])


def keyed(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    index = {r["source_id"]: r for r in rows}
    if len(rows) != 256 or len(index) != len(rows):
        raise ValueError("Expected 256 distinct validation clips")
    return index


def changes(differences):
    values = list(differences)
    return dict(fewer_errors=sum(x < 0 for x in values), same_error_count=values.count(0),
                more_errors=sum(x > 0 for x in values))


def validation(root, report, entries):
    manifest = root / "PRIVATE-parent/freeze/validation.jsonl"
    clips = keyed(verified(manifest, report["identity"]["validation_sha256"]))
    if any(r["split"] != "validation" or not r["speaker_hash"] for r in clips.values()):
        raise ValueError("Expected frozen validation only")
    results, per_clip, digests = {}, {}, {}
    for step, entry in zip(STEPS, entries):
        path = root / f"PRIVATE-val-{step:06}.jsonl"
        rows = keyed(path)
        if rows.keys() != clips.keys():
            raise ValueError("Validation IDs differ")
        counts = Counter()
        per_clip[step] = {}
        for key, row in rows.items():
            if row["reference"] != clips[key]["text_normalized"]:
                raise ValueError("Normalized validation references differ")
            score = edits(row["reference"], row["hypothesis"])
            per_clip[step][key] = score["word_errors"]
            counts.update(score)
        if any(counts[k] != entry["validation"][k] for k in ("word_errors", "reference_words", "exact_matches")):
            raise ValueError("Saved transcripts disagree with the epoch report")
        results[step] = summary(counts)
        digests[step] = sha(path)
    diff = {k: per_clip[STEPS[1]][k] - per_clip[STEPS[0]][k] for k in clips}
    groups = defaultdict(lambda: [0, 0])
    for key, item in clips.items():
        group = groups[item["speaker_hash"]]
        group[0] += diff[key]
        group[1] += len(item["text_normalized"].split())
    if len(groups) != report["data"]["validation"]["speakers"]:
        raise ValueError("Speaker count differs from the frozen validation split")
    # Cluster bootstrap: sample the same speakers for both systems, retaining all their clips.
    seed, repeats = report["identity"]["seed"], 10000
    rng = random.Random(seed)
    units = [groups[k] for k in sorted(groups)]
    samples = []
    for _ in range(repeats):
        chosen = rng.choices(units, k=len(units))
        samples.append(100 * sum(x[0] for x in chosen) / sum(x[1] for x in chosen))
    samples.sort()
    interval = [samples[249], samples[9749]]
    delta = 100 * sum(diff.values()) / results[STEPS[0]]["reference_words"]
    print(f"Validation WER change (new minus old) {delta:+.3f} pp | descriptive 95% interval {interval}")
    print("Clips", changes(diff.values()), "Speakers", changes(x[0] for x in units))
    return dict(results=results, transcript_sha256=digests, clips=changes(diff.values()),
                speakers=changes(x[0] for x in units), delta_wer_pp=delta,
                paired_speaker_bootstrap=dict(repeats=repeats, seed=seed, percentile_95_pp=interval,
                limitation="Exploratory only. Repeated checkpoint selection used this validation set."))


def personal(root, report, entries, out, ice):
    import torch
    from corpus import waveform
    from fit import Frontend, load_state, runtime
    from phase_common import CFG, FA_PIN, normalize_text
    from recognition import Recipe, persian_tokenizer, strict

    pairs = json.loads((out / "PRIVATE-input.json").read_text(encoding="utf-8"))
    if len(pairs) != 5 or any(not name for name, _ in pairs):
        raise ValueError("Enter exactly five distinct personal WAV paths")
    env = runtime()
    if env["versions"] != report["identity"]["versions"] or env["precision"] != report["identity"]["precision"]:
        raise ValueError("Environment drift")
    sp, _ = persian_tokenizer()
    recipe = Recipe(ice)
    features, rows, seen = [], [], set()
    for name, reference in pairs:
        path = Path(name)
        if not path.is_absolute() or path.suffix.lower() != ".wav" or not path.is_file():
            raise ValueError("Use absolute paths to your five private WAVs")
        samples, facts = waveform(path)
        if samples is None or facts["waveform_sha256"] in seen:
            raise ValueError("Use five distinct non-silent recordings, 0.5 to 25 seconds each")
        seen.add(facts["waveform_sha256"])
        x = Frontend(path.parent).fbank([torch.from_numpy(samples)])[0].unsqueeze(0).cuda()
        if x.size(-1) != 80 or not torch.isfinite(x).all().item():
            raise ValueError("Invalid input features")
        features.append(x)
        rows.append(dict(name=path.name, audio_sha256=sha(path), reference=normalize_text(reference), predictions={}))
    scored = all(r["reference"] for r in rows)
    if not scored and any(r["reference"] for r in rows):
        raise ValueError("Fill all five references or leave all five empty for transcription only")
    results = {}
    for step, entry in zip(STEPS, entries):
        if step == STEPS[0]:
            path = root / "PRIVATE-parent" / entry["checkpoint"]["file"]
            state = load_state(verified(path, entry["checkpoint"]["sha256"]))
            if state["step"] != step or state["validation"] != entry["validation"]:
                raise ValueError("Previous winner differs from the reviewed run")
        else:
            path = root / "PRIVATE-persian-recognizer.pt"
            state = load_state(verified(path, report["recognizer_export"]["sha256"]))
            if (state["training_checkpoint_sha256"] != entry["checkpoint"]["sha256"]
                    or state["tokenizer_sha256"] != FA_PIN["sha256"]
                    or state["icefall_revision"] != CFG["icefall_revision"] or state["model_args"] != CFG["base_args"]):
                raise ValueError("Export does not match the reviewed model")
        model = recipe.single()
        strict(model, state["model"])
        del state
        for module in model.modules():
            if hasattr(module, "batch_count"):
                module.batch_count = step
        for module in model.encoder.modules():
            if hasattr(module, "batch_count"):
                module.batch_count = report["policy"]["encoder_start"] + step - report["policy"]["encoder_step_origin"]
        model.cuda().eval()
        counts = Counter()
        with torch.no_grad():
            for x, row in zip(features, rows):
                encoded, n = model.encoder(x, torch.tensor([x.shape[1]], device="cuda"))
                ids = recipe.greedy(model, encoded[:, :n.item()], max_sym_per_frame=1)
                hyp = normalize_text(sp.decode(ids))
                score = edits(row["reference"], hyp) if scored else None
                if scored:
                    counts.update(score)
                row["predictions"][step] = dict(text=hyp, counts=score)
        del model
        results[step] = summary(counts) if scored else None
        print("Step", step, results[step] if scored else "Transcription only")
    save(out / "PRIVATE-comparison.json", rows)
    return dict(results=results, recordings=len(rows), scored=scored, environment=env,
                limitation="Personal recordings only. Not a population estimate or a selection criterion.")


def main():
    mode, override, output, *rest = sys.argv[1:]
    start = time.monotonic()
    root, out = locate(override), Path(output)
    report = json.loads(verified(root / "rnnt-epoch7.json", REPORT).read_bytes())
    entries = [report["previous_best"], report["history"][-1]]
    if tuple(e["step"] for e in entries) != STEPS or report["test_scored"] or report["selected_step"] != STEPS[1]:
        raise ValueError("Expected reviewed epochs 5 and 7")
    if mode == "validation":
        result = validation(root, report, entries)
    elif mode == "personal":
        result = personal(root, report, entries, out, Path(rest[0]))
    else:
        raise ValueError("Unknown review mode")
    path = out / f"{mode}-paired.json"
    save(path, dict(mode=mode, report_sha256=REPORT, script_sha256=sha(Path(__file__)), steps=STEPS,
                    test_scored=False, optimizer_updates=0, elapsed_seconds=time.monotonic()-start, **result))
    print("Aggregate report", path)


if __name__ == "__main__":
    main()
