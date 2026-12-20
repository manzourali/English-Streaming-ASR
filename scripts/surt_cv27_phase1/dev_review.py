"""One read-only comparison on a new speaker-diverse CV27 development panel."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import random
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

import torch

import paired_review as paired
from corpus import DATA, DATASET, EXPOSURE_PIN, KEYS, PREFIX, digest, selections, walk_records, waveform
from fit import Frontend, load_state, runtime
from phase_common import CFG, FA_PIN, ROOT, head, normalize_text, read, rows, sha, verify, write, write_rows
from recognition import Recipe, persian_tokenizer, strict
from rnnt_fbank import available

INPUT = Path("/kaggle/input")
HOME = Path("/kaggle/working/surt-cv27-phase1")


def check_time(deadline):
    if time.monotonic() > deadline:
        raise TimeoutError("Development review exceeded its compute budget")


def locate(override, local, pattern, label):
    if override:
        return Path(override)
    if local and local.exists():
        return local
    matches = list(INPUT.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {label}, found {len(matches)}. Check the mounts or override.")
    return matches[0]


def exclusions(frozen, pins, mini):
    receipt = read(verify(frozen / "frozen.json", pins["frozen_sha256"]))
    known = defaultdict(set)

    def add(row):
        for key in KEYS:
            if row.get(key):
                known[key].add(row[key])

    for split, expected in (("train", 30411), ("validation", 256)):
        data = rows(verify(frozen / (split + ".jsonl"), pins[split + "_sha256"]))
        if len(data) != expected or any(r["split"] != split or not all(r.get(k) for k in KEYS) for r in data):
            raise ValueError("Invalid frozen split")
        for r in data:
            add(r)
    ledgers = {Path(p["path"]).name: p["sha256"] for p in read(EXPOSURE_PIN)["files"]}
    if ledgers != receipt["prior_exposure_ledgers"]:
        raise ValueError("Mini ledger pins differ from the original split")
    roots = [Path(mini)] if mini else [INPUT, HOME / "runs"]
    for name, expected in ledgers.items():
        found = next((p for root in roots for p in root.rglob(name)
                      if p.is_file() and p.stat().st_size < 64*2**20 and sha(p) == expected), None)
        if found is None:
            raise FileNotFoundError(f"Attach surt-mini-1b-20261119-d or set MINI_ROOT. Missing verified {name}")
        for row in walk_records(read(found)):
            add(row)
    print("Verified inputs | train, old validation and three mini ledgers", flush=True)
    return known, receipt


def dev_rows(archive, spec, sp, deadline):
    if archive.stat().st_size != DATASET["archive_bytes"] or DATASET["archive_sha256"] != spec["archive_sha256"]:
        raise ValueError("Expected the original CV27 Persian archive")
    print("Verifying mounted CV27 archive (no download)", flush=True)
    hasher = hashlib.sha256()
    with archive.open("rb") as stream:
        for i, block in enumerate(iter(lambda: stream.read(8*2**20), b""), 1):
            check_time(deadline)
            hasher.update(block)
            if i % 64 == 0:
                print(f"Verifying archive | {stream.tell()/DATASET['archive_bytes']:.0%}", flush=True)
    if hasher.hexdigest() != spec["archive_sha256"]:
        raise ValueError("The mounted archive differs from the original CV27 release")
    print("Verified inputs | locating only dev.tsv", flush=True)
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            check_time(deadline)
            if member.name.removeprefix("./") != f"{PREFIX}/dev.tsv":
                continue
            if not member.isfile() or not 0 < member.size <= DATA["max_metadata_bytes"]:
                raise ValueError("Invalid dev.tsv")
            with source.extractfile(member) as stream:
                raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != spec["dev_tsv_sha256"]:
                raise ValueError("Unexpected dev.tsv hash")
            records = selections({"validation": raw}, sp)
            for row in records:
                if not row["exclusion"] and (not row["text_normalized"] or
                        row["labels"] != sp.encode(row["text_normalized"], out_type=int)):
                    raise ValueError("Development normalization or BPE drift")
            return records
    raise FileNotFoundError("The pinned dev.tsv member was not found")


def panel(archive, scratch, known, spec, sp, deadline):
    records = dev_rows(archive, spec, sp, deadline)
    excluded = Counter()
    candidates = {}
    banned = set(known["speaker_hash"])
    for row in records:
        if any(row.get(k) in known[k] for k in ("source_id", "source_id_sha256")):
            banned.add(row["speaker_hash"])
    for row in records:
        if row["exclusion"]:
            excluded[row["exclusion"]] += 1
        elif row["speaker_hash"] in banned:
            excluded["known_speaker_or_source"] += 1
        elif row["source_id"] in candidates:
            raise ValueError("Repeated development source ID")
        else:
            candidates[row["source_id"]] = row
    remaining = set(candidates)
    print(f"Checking the clip cache | scanning archive for {len(remaining)} eligible dev recordings", flush=True)
    size = 0
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            check_time(deadline)
            path = Path(member.name.removeprefix("./"))
            if path.parent.as_posix() != PREFIX + "/clips" or path.name not in remaining:
                continue
            if not member.isfile() or not 0 < member.size <= DATA["max_clip_bytes"]:
                raise ValueError("Invalid development MP3 member")
            size += member.size
            if size > spec["scratch_limit_bytes"]:
                raise OSError("Temporary MP3 budget exceeded")
            row = candidates[path.name]
            remaining.remove(path.name)
            audio_path = scratch / path.name
            with source.extractfile(member) as stream:
                audio_path.write_bytes(stream.read())
            row["original_sha256"] = sha(audio_path)
            samples, info = waveform(audio_path)
            row.update(info)
            if samples is None:
                row["exclusion"] = info["exclusion"]
            if any(row.get(k) in known[k] for k in KEYS[1:]):
                banned.add(row["speaker_hash"])
            done = len(candidates) - len(remaining)
            if done % 500 == 0 or not remaining:
                print(f"Verified inputs | dev audio {done}/{len(candidates)}", flush=True)
            if not remaining:
                break
    if remaining:
        raise ValueError("Missing development clips")
    seen, groups = defaultdict(set), defaultdict(list)
    for row in candidates.values():
        if row["exclusion"]:
            excluded[row["exclusion"]] += 1
        elif row["speaker_hash"] in banned:
            excluded["audio_linked_speaker"] += 1
        elif any(row[k] in seen[k] for k in KEYS[1:]):
            excluded["duplicate"] += 1
        else:
            for k in KEYS:
                seen[k].add(row[k])
            groups[row["speaker_hash"]].append(row)
    if any(seen[k] & known[k] for k in KEYS) or not groups:
        raise ValueError("Development overlap or empty pool")
    # Take one clip per speaker before considering second clips, and so on.
    seed = spec["seed"]
    ranked = []
    for speaker, items in groups.items():
        items.sort(key=lambda r: digest(f"{seed}:dev-clip:{r['source_id']}"))
        order = digest(f"{seed}:dev-speaker:{speaker}")
        ranked.extend((i, order, r) for i, r in enumerate(items))
    selected = [r for _, _, r in sorted(ranked, key=lambda x: x[:2])[:spec["max_clips"]]]
    if len(selected) <= 256 or len(groups) <= 194 or len(ranked) + sum(excluded.values()) != len(records):
        raise ValueError("The development panel did not expand speaker and clip coverage")
    return selected, dict(official_dev=len(records), eligible=len(ranked), exclusions=dict(excluded),
                          clips=len(selected), speakers=len({r["speaker_hash"] for r in selected}),
                          seconds=sum(r["duration_seconds"] for r in selected), scratch_bytes=size,
                          reference_words=sum(len(r["text_normalized"].split()) for r in selected),
                          unknown_tokens=sum(r["unknown"] for r in selected),
                          label_tokens=sum(len(r["labels"]) for r in selected),
                          exact_overlap={k: len(seen[k] & known[k]) for k in KEYS})


def models_for(roots, reports, recipe, spec):
    models, checkpoints = {}, {}
    for key, arm, step in (("parent", "B", 71844), ("A_final", "A", 79386),
                           ("A_selected", "A", 73729), ("B", "B", 79386)):
        report = reports[arm]
        entry, = [e for e in report["history"] if e["step"] == step]
        path = roots[arm] / entry["checkpoint"]["file"]
        if key == "parent":
            path = roots[arm] / "PRIVATE-parent" / path.name
        expected = entry["checkpoint"]["sha256"]
        if key == "parent" and expected != spec["parent_sha256"]:
            raise ValueError("Parent pin mismatch")
        if step == 79386 and expected != spec["arms"][arm]["final_sha256"]:
            raise ValueError("Final checkpoint pin mismatch")
        state = load_state(verify(path, expected), None if key == "parent" else report["identity"])
        if state["step"] != step or state["validation"] != entry["validation"]:
            raise ValueError("Checkpoint metadata mismatch")
        model = recipe.single()
        strict(model, state["model"])
        del state
        for module in model.modules():
            if hasattr(module, "batch_count"):
                module.batch_count = step
        for module in model.encoder.modules():
            if hasattr(module, "batch_count"):
                module.batch_count = report["policy"]["encoder_start"] + step - report["policy"]["encoder_step_origin"]
        models[key] = model.cuda().eval()
        checkpoints[key] = dict(step=step, sha256=expected)
        print(f"Strict reload OK | {key} | {step}", flush=True)
    return models, checkpoints


def difference(groups, scores, old, spec, new="B"):
    units = [groups[k] for k in sorted(groups)]
    rng = random.Random(spec["seed"])
    samples = []
    for _ in range(spec["bootstrap_repeats"]):
        draw = rng.choices(units, k=len(units))
        samples.append(100*sum(d for d, _ in draw)/sum(n for _, n in draw))
    samples.sort()
    n = len(samples)
    return dict(delta_wer_pp=100*(scores[new]["wer"]-scores[old]["wer"]),
                percentile_95_pp=[samples[int(.025*n)-1], samples[int(.975*n)-1]],
                speakers=paired.changes(d for d, _ in units))


@torch.no_grad()
def decode(selected, frontend, models, recipe, sp, spec, deadline, out):
    totals = {k: Counter() for k in models}
    groups = {k: defaultdict(lambda: [0, 0]) for k in models if k != "B"}
    private = []
    start = time.monotonic()
    for i, row in enumerate(selected, 1):
        check_time(deadline)
        x, lens = frontend.batch([row])
        ref, hypotheses, errors = row["text_normalized"], {}, {}
        for key, model in models.items():
            encoded, count = model.encoder(x, lens)
            if not 0 < count.item() <= encoded.size(1) or not torch.isfinite(encoded).all().item():
                raise ValueError("Invalid encoder output")
            ids = recipe.greedy(model, encoded[:, :count.item()], max_sym_per_frame=spec["greedy_max_sym_per_frame"])
            text = normalize_text(sp.decode(ids))
            score = paired.edits(ref, text)
            totals[key].update(score)
            totals[key].update(empty_texts=int(not text))
            hypotheses[key] = text
            errors[key] = score["word_errors"]
        for key in groups:
            group = groups[key][row["speaker_hash"]]
            group[0] += errors["B"] - errors[key]
            group[1] += len(ref.split())
        private.append(dict(source_id=row["source_id"], reference=ref, hypotheses=hypotheses))
        if i == 1 or i % 16 == 0 or i == len(selected):
            eta = (time.monotonic()-start)*(len(selected)-i)/i/60
            print(f"[dev] {100*i/len(selected):.1f}% | step {i}/{len(selected)} | 4 models | ETA {eta:.1f} min", flush=True)
    write_rows(out / "PRIVATE-dev-predictions.jsonl", private)
    scores = {k: paired.summary(v) for k, v in totals.items()}
    for key, score in scores.items():
        print(f"Step {key} | {score['word_errors']}/{score['reference_words']} | WER {score['wer']:.2%}", flush=True)
    return scores, {"B_minus_" + k: difference(g, scores, k, spec) for k, g in groups.items()}


def main():
    start = time.monotonic()
    out, ice = map(Path, sys.argv[1:3])
    root, archive, mini = sys.argv[3:]
    spec = read(out / "dev_review.json")
    deadline = start + spec["deadline_seconds"]
    env = runtime()
    roots, reports = {}, {}
    for arm, pin in spec["arms"].items():
        name = pin["attempt"]
        folder = locate(str(Path(root) / name) if root else "", HOME / "rnnt-epoch8" / name,
                        "**/" + name, "Notebook 31 full output")
        r = read(verify(folder / "rnnt-epoch8.json", pin["report_sha256"]))
        if r["arm"] != arm or r["test_scored"] or r["status"] != "complete" or r["selected_step"] != pin["selected"]:
            raise ValueError("Unexpected training report")
        roots[arm], reports[arm] = folder, r
    pins = reports["B"]["identity"]
    if (dict(pins, specaugment_arm="A") != reports["A"]["identity"]
            or env["versions"] != pins["versions"] or env["precision"] != pins["precision"]
            or head(ROOT) != spec["project_sha"] or pins["project_sha"] != spec["project_sha"]
            or CFG["icefall_revision"] != spec["icefall_sha"] or pins["icefall_sha"] != spec["icefall_sha"]
            or FA_PIN["sha256"] != pins["tokenizer_sha256"] or pins["frozen_sha256"] != spec["frozen_sha256"]
            or pins["archive_sha256"] != spec["archive_sha256"] or pins["seed"] != spec["seed"]):
        raise ValueError("Training contract differs from the matched experiment")
    archive = locate(archive, None, "**/" + DATASET["filename"], "cv27-download archive")
    known, receipt = exclusions(roots["B"] / "PRIVATE-parent/freeze", pins, mini)
    if receipt["source_audit"]["tsv_sha256"]["validation"] != spec["dev_tsv_sha256"]:
        raise ValueError("Training and review dev.tsv pins differ")
    if available(out, spec["working_bytes"]) < spec["scratch_limit_bytes"] + 2**30:
        raise OSError("Keep at least 2 GiB free or start a clean session.")
    sp, _ = persian_tokenizer()
    recipe = Recipe(ice)
    torch.cuda.reset_peak_memory_stats()
    models, checkpoints = models_for(roots, reports, recipe, spec)
    write(out / "PRIVATE-run.json", dict(command=sys.argv, archive=str(archive), roots={k:str(v) for k,v in roots.items()}))
    with TemporaryDirectory(dir=out, prefix="scratch-") as tmp:
        selected, data = panel(archive, Path(tmp), known, spec, sp, deadline)
        manifest = out / "PRIVATE-dev.jsonl"
        write_rows(manifest, selected)
        print(f"Verified inputs | frozen development panel | {data['clips']} clips | {data['speakers']} speakers", flush=True)
        scores, comparisons = decode(selected, Frontend(Path(tmp)), models, recipe, sp, spec, deadline, out)
    report = out / "dev-review.json"
    write(report, dict(attempt=out.name, policy=spec, environment=env, data=data, checkpoints=checkpoints,
                       source_sha256={f.name:sha(f) for f in out.glob("*.py")}, manifest_sha256=sha(manifest),
                       tokenizer_sha256=FA_PIN["sha256"], mini_ledgers=receipt["prior_exposure_ledgers"],
                       scorer=reports["B"]["scorer"], results=scores, comparisons=comparisons,
                       test_scored=False, optimizer_updates=0, elapsed_seconds=time.monotonic()-start,
                       peak_gpu_bytes=torch.cuda.max_memory_allocated(), quality_gate="OPEN",
                       limitations=receipt["limitations"] + ["Development only. One seed. Exact-match exclusions only."]))
    print("Share only the aggregate report", report, flush=True)


if __name__ == "__main__":
    main()
