"""Review candidate audio and freeze held-out panels before bilingual CFT.

The full candidate catalogue remains immutable. Train quality is scoped to
reviewed strata; uncertain evaluation conditions require individual review.
"""

import argparse
from collections import Counter, defaultdict, deque
import heapq
import json
import os
from pathlib import Path
import shutil
import uuid

import prepare_data as base
import assemble_data as assembly
try:
    from streaming_asr.datasets.cft_assembly_audio import AssemblyAudioReader
    from streaming_asr.datasets.cft_mounted_audio import locate_dataset
except ModuleNotFoundError:
    from cft_assembly_audio import AssemblyAudioReader
    from cft_mounted_audio import locate_dataset

GROUPS = ("FA-clean", "FA-noisy", "EN-clean", "EN-noisy")
HELDOUT = ("dev", "test")
POLICIES = ("retain", "reviewed_only", "exclude")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checksum(value):
    return base.digest(base.canonical(value))


def check_object(value, key):
    require(checksum({k: v for k, v in value.items() if k != key}) == value[key], f"Invalid {key}")


def signed_object(value, key):
    return {**value, key: checksum(value)}


def manifest_hash(path, sha):
    require(path.is_file() and base.file_hash(path) == sha, f"Manifest SHA differs: {path.name}")


def reference_hash(row):
    return checksum([row["language"], row["text_normalized"]])


def rank(row, cfg, context):
    return int(base.digest(f"{cfg['seed']}:{context}:{row['id']}".encode()), 16)


def source_key(row):
    return row.get("speaker_id") or row["source_id"]


def stratum(row):
    prefix = f"{row['corpus']}/{row['condition']}"
    if row["corpus"] == "cv27":
        return prefix + "/" + row["energy_contrast_band"]
    if row["corpus"] == "gigaspeech":
        return prefix + "/" + str(row["source_type"])
    return prefix


def find_assembly(roots, cfg, override):
    candidates = [Path(override)] if override else [folder / cfg["assembly_attempt"] for folder in roots]
    valid = []
    for folder in candidates:
        report_path = folder / "assembly-review.json"
        if report_path.is_file() and base.file_hash(report_path) == cfg["assembly_report_sha256"]:
            report = base.load_json(report_path)
            require(report["attempt"] == cfg["assembly_attempt"] and report["manifests"] == cfg["assembly_manifests"]
                    and report["variant_rows"] == cfg["assembly_variant_rows"] and report["base_rows_selected"] == cfg["assembly_base_rows"]
                    and report["all_groups_splits_nonempty"] and report["known_exact_identity_splits_disjoint"],
                    "Unexpected assembly report")
            for name, sha in cfg["assembly_manifests"].items():
                manifest_hash(folder / name, sha)
            valid.append((folder, report))
    require(valid, "Attach the final corrected Notebook 40 output or set ASSEMBLY_OVERRIDE to its assembly catalogue directory")
    return valid[0]


def initialize_sources(root, inputs, cfg, assembly_cfg, data_policy, override, libri_override):
    roots = assembly.cft_roots(inputs, root)
    local_assembly = root.parent / "assembly-cv27-mp3-v2"
    if (local_assembly / "cv27-inventory.json").is_file() and local_assembly not in roots:
        roots.append(local_assembly)
    folder, report = find_assembly(roots, cfg, override)
    require(report["code_sha256"] == cfg["assembly_code_sha256"] == assembly.source_hashes(),
            "Embedded audio preparation source differs from the verified assembly")
    _, _, _, paths = assembly.load_upstream(roots, assembly_cfg, data_policy)
    inv = report["cv27_inventory"]
    cv_paths, seen = assembly.cv_shards(roots, checksum(inv), assembly_cfg["cv27_decoder_recovery"]["failed_inventory_sha256"])
    require(len(cv_paths) == report["cv27_audio_shards"] and len(seen) == report["cv27_audio_accounted_rows"],
            "Attach all 87 corrected CV27 shards from Notebook 40")
    paths.update(cv_paths)
    libri = locate_dataset(inputs, "victorling/librispeech-clean", libri_override)
    locator = {"catalogue": str(folder), "shards": {key: str(path) for key, path in paths.items()}, "libri": str(libri)}
    base.write_json(root / "PRIVATE-source-locations.json", locator)
    print(f"Verified assembly input and {len(paths)} original source shards", flush=True)
    return folder


def context(root, cfg):
    loc = base.load_json(root / "PRIVATE-source-locations.json")
    catalogue = Path(loc["catalogue"])
    require(base.file_hash(catalogue / "assembly-review.json") == cfg["assembly_report_sha256"], "Assembly report changed")
    reader = AssemblyAudioReader({key: Path(path) for key, path in loc["shards"].items()},
                                 {"victorling/librispeech-clean": Path(loc["libri"])})
    noise_path = catalogue / "PRIVATE-noise.jsonl"
    manifest_hash(noise_path, cfg["assembly_manifests"][noise_path.name])
    noise = {row["id"]: row for row in base.records(noise_path)}
    require(len(noise) == 911, "Noise bank differs")
    return catalogue, reader, noise


def discovered_quality_roots(inputs):
    for parent, directories, names in os.walk(inputs):
        if "quality-plan.json" in names:
            yield Path(parent)
            directories.clear()
        else:
            directories[:] = [d for d in directories if d not in ("shards", "cv27-shards", "LibriSpeech", "clips")]


def restore_review(root, inputs, cfg):
    """Recover small review state and (if present) the frozen training metadata."""
    for folder in discovered_quality_roots(inputs):
        plan = base.load_json(folder / "quality-plan.json")
        check_object(plan, "plan_id")
        if (plan["config_sha256"] != checksum(cfg) or plan["assembly_report_sha256"] != cfg["assembly_report_sha256"]
                or plan["quality_code_sha256"] != base.file_hash(Path(__file__))):
            continue
        for name in ("quality-plan.json", "train-freeze.json", "panel-plan.json"):
            source, destination = folder / name, root / name
            if source.is_file():
                if destination.is_file():
                    require(base.file_hash(source) == base.file_hash(destination), f"Mounted review states disagree: {name}")
                else:
                    shutil.copyfile(source, destination)
        if (folder / "train-freeze.json").is_file():
            freeze = base.load_json(folder / "train-freeze.json")
            check_object(freeze, "freeze_id")
            destination = root / "PRIVATE-train.jsonl"
            if not destination.is_file():
                source = folder / destination.name
                manifest_hash(source, freeze["train_sha256"])
                base.ensure_space(root, source.stat().st_size + int(cfg["reserve_gib"] * base.GIB))
                shutil.copyfile(source, destination)
            manifest_hash(destination, freeze["train_sha256"])
        for source in (folder / "decisions").glob("review-*.json"):
            destination = root / "decisions" / source.name
            destination.parent.mkdir(exist_ok=True)
            if destination.exists():
                require(base.file_hash(source) == base.file_hash(destination), "Conflicting decision receipts")
            else:
                shutil.copyfile(source, destination)
        print(f"Restored compatible review state from {folder}", flush=True)


def keep_top(heap, row, cfg, key, limit):
    item = (-rank(row, cfg, key), row["id"], row)
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def training_plan(root, catalogue, cfg):
    path = root / "quality-plan.json"
    if path.exists():
        plan = base.load_json(path)
        check_object(plan, "plan_id")
        require(plan["config_sha256"] == checksum(cfg) and plan["assembly_report_sha256"] == cfg["assembly_report_sha256"]
                and plan["quality_code_sha256"] == base.file_hash(Path(__file__)),
                "Training review plan differs from the pinned configuration")
        return plan
    n = cfg["train_review_per_stratum"]
    primary, fallback, counts, samples = defaultdict(dict), defaultdict(list), Counter(), Counter()
    count = 0
    for row in base.records(catalogue / "PRIVATE-unified-candidates.jsonl"):
        count += 1
        if row["split"] != "train":
            continue
        key = stratum(row)
        counts[key] += 1
        samples[key] += row["num_samples"]
        source = source_key(row)
        order = rank(row, cfg, key)
        previous = primary[key].get(source)
        if previous is None or order < previous[0]:
            primary[key][source] = (order, row)
        keep_top(fallback[key], row, cfg, key, n)
    require(count == cfg["assembly_variant_rows"], "Unexpected candidate row count")
    strata = []
    for key in sorted(counts):
        rows = [item[1] for item in sorted(primary[key].values(), key=lambda item: item[0])[:n]]
        existing = {row["id"] for row in rows}
        rows.extend(item[2] for item in sorted(fallback[key], reverse=True) if item[2]["id"] not in existing)
        rows = rows[:min(n, counts[key])]
        require(len(rows) == min(n, counts[key]), f"Incomplete training sample for {key}")
        strata.append({"key": key, "candidate_rows": counts[key], "candidate_hours": samples[key]/base.SAMPLE_RATE/3600,
                       "review_rows": rows})
    plan = signed_object({"config_sha256": checksum(cfg), "assembly_report_sha256": cfg["assembly_report_sha256"],
                          "quality_code_sha256": base.file_hash(Path(__file__)),
                          "strata": strata}, "plan_id")
    base.write_json(path, plan)
    print(f"Train quality plan {plan['plan_id'][:12]} | {sum(len(s['review_rows']) for s in strata)} clips", flush=True)
    return plan


def plan_for_stage(root, stage):
    path = root / ("quality-plan.json" if stage == "train" else "panel-plan.json")
    require(path.is_file(), f"Create the {stage} review plan first")
    plan = base.load_json(path)
    check_object(plan, "plan_id")
    require(plan["quality_code_sha256"] == base.file_hash(Path(__file__)), "The review plan belongs to another source version")
    return plan


def review_items(plan, stage):
    if stage == "train":
        return {row["id"]: (entry["key"], row) for entry in plan["strata"] for row in entry["review_rows"]}
    return {row["id"]: (pool["key"], row) for pool in plan["pools"] if pool["manual"] for row in pool["rows"]}


def decisions_for(root, plan, stage):
    result = {}
    items = review_items(plan, stage)
    for path in sorted((root / "decisions").glob("review-*.json")):
        receipt = base.load_json(path)
        check_object(receipt, "receipt_sha256")
        if receipt["phase"] != stage or receipt["plan_id"] != plan["plan_id"]:
            continue
        for decision in receipt["items"]:
            require(decision["id"] in items and decision["reference_sha256"] == reference_hash(items[decision["id"]][1]),
                    "Review receipt references another clip or reference")
            prior = result.get(decision["id"])
            require(prior is None or prior == decision, "Conflicting immutable decisions for a clip")
            result[decision["id"]] = decision
    return result


def next_items(plan, decisions, stage, batch_size):
    if stage == "train":
        return [(key, row) for key, row in review_items(plan, stage).values() if row["id"] not in decisions][:batch_size]
    next_batch = []
    for pool in plan["pools"]:
        if not pool["manual"]:
            continue
        accepted = sum(decisions.get(row["id"], {}).get("decision") == "accept" for row in pool["rows"])
        needed = max(0, pool["target"]-accepted)
        pending = [row for row in pool["rows"] if row["id"] not in decisions]
        require(len(pending) >= needed, f"Review reserve exhausted for {pool['key']}; inspect quality before adjusting the panel plan")
        next_batch.extend((pool["key"], row) for row in pending[:needed])
        if len(next_batch) >= batch_size:
            break
    return next_batch[:batch_size]


def render_checked(reader, row, noise):
    pcm, evidence = reader.render(row, noise)
    require(len(pcm) == row["num_samples"], "Rendered duration differs from the manifest")
    sha = base.digest(pcm.astype("<i2").tobytes())
    if evidence is not None:
        require(abs(evidence["measured_snr_db"]-row["noise_recipe"]["snr_db"]) < 1e-6,
                "Synthetic SNR differs from the pinned recipe")
    else:
        require(sha == row["waveform_sha256"], "Rendered base waveform SHA differs")
    return pcm, sha, evidence


def render_batch(root, cfg, stage, batch_size):
    _, reader, noise = context(root, cfg)
    plan = plan_for_stage(root, stage)
    decisions = decisions_for(root, plan, stage)
    items = next_items(plan, decisions, stage, batch_size)
    if not items:
        base.write_json(root / "latest-review-batch.json", {"stage": stage, "complete": True})
        print(f"{stage}: review queue complete", flush=True)
        return
    folder = root / "review-batches" / f"{stage}-{uuid.uuid4().hex[:12]}"
    folder.mkdir(parents=True)
    batch = []
    for index, (key, row) in enumerate(items, 1):
        base.ensure_space(root, int(cfg["reserve_gib"] * base.GIB) + 32*1024**2)
        pcm, sha, noise_evidence = render_checked(reader, row, noise)
        path = folder / f"{index:02d}.flac"
        path.write_bytes(base.flac_bytes(pcm))
        batch.append({"index": index, "key": key, "id": row["id"], "group": row["group"], "split": row["split"],
                      "condition": row["condition"], "text_original": row["text_original"],
                      "text_normalized": row["text_normalized"], "duration": row["duration"],
                      "reference_sha256": reference_hash(row), "rendered_waveform_sha256": sha,
                      "preview": path.name, "preview_sha256": base.file_hash(path), "noise_evidence": noise_evidence,
                      "prompt_seen_in_train": row.get("prompt_seen_in_train")})
    record = signed_object({"phase": stage, "plan_id": plan["plan_id"], "items": batch}, "batch_sha256")
    path = folder / "PRIVATE-batch.json"
    base.write_json(path, record)
    base.write_json(root / "latest-review-batch.json", {"stage": stage, "complete": False, "path": str(path)})
    print(f"Ready for private review: {path} | {len(batch)} examples", flush=True)


def record_batch(root, cfg, batch_path, responses):
    batch = base.load_json(batch_path)
    check_object(batch, "batch_sha256")
    stage = batch["phase"]
    plan = plan_for_stage(root, stage)
    require(batch["plan_id"] == plan["plan_id"], "Review batch belongs to another plan")
    items = review_items(plan, stage)
    prior = decisions_for(root, plan, stage)
    require(isinstance(responses["accept_remaining"], bool) and isinstance(responses["reviewer"], str)
            and bool(responses["reviewer"].strip()), "Provide explicit review decisions and a reviewer label")
    accept = set(responses["accept"])
    reject = {int(key): reason for key, reason in responses["reject"].items()}
    indexes = {entry["index"] for entry in batch["items"]}
    require(accept <= indexes and set(reject) <= indexes and not (accept & reject.keys()), "Invalid or overlapping review indexes")
    require(all(reason in cfg["reject_reasons"] for reason in reject.values()), "Unknown rejection reason")
    if responses["accept_remaining"]:
        accept |= indexes - reject.keys()
    require(accept or reject, "Enter explicit decisions after listening")
    saved = []
    for entry in batch["items"]:
        i = entry["index"]
        if i not in accept and i not in reject:
            continue
        key, row = items[entry["id"]]
        require(key == entry["key"] and entry["reference_sha256"] == reference_hash(row), "Review item differs from plan")
        manifest_hash(batch_path.parent / entry["preview"], entry["preview_sha256"])
        decision = {"id": row["id"], "key": key, "decision": "accept" if i in accept else "reject",
                    "reason": reject.get(i), "reference_sha256": entry["reference_sha256"],
                    "rendered_waveform_sha256": entry["rendered_waveform_sha256"]}
        require(row["id"] not in prior or prior[row["id"]] == decision, "A previous immutable decision differs")
        if row["id"] not in prior:
            saved.append(decision)
    if saved:
        folder = root / "decisions"
        folder.mkdir(exist_ok=True)
        receipt = signed_object({"phase": stage, "plan_id": plan["plan_id"], "batch_sha256": batch["batch_sha256"],
                                 "reviewer": responses["reviewer"], "items": saved}, "receipt_sha256")
        base.write_json(folder / f"review-{uuid.uuid4().hex[:12]}.json", receipt)
    print(f"Recorded {len(saved)} explicit decisions", flush=True)
    status(root, stage)


def status(root, stage):
    plan = plan_for_stage(root, stage)
    decisions = decisions_for(root, plan, stage)
    if stage == "train":
        entries = [(s["key"], s["review_rows"], len(s["review_rows"])) for s in plan["strata"]]
    else:
        entries = [(p["key"], p["rows"], p["target"]) for p in plan["pools"] if p["manual"]]
    for key, rows, target in entries:
        accepted = sum(decisions.get(row["id"], {}).get("decision") == "accept" for row in rows)
        rejected = sum(decisions.get(row["id"], {}).get("decision") == "reject" for row in rows)
        done = accepted+rejected >= target if stage == "train" else accepted >= target
        print(f"{key}: accepted={accepted} rejected={rejected} target={target} complete={done}", flush=True)


def freeze_training(root, cfg, policies):
    plan = plan_for_stage(root, "train")
    decisions = decisions_for(root, plan, "train")
    items = review_items(plan, "train")
    require(set(decisions) == set(items), f"Finish {len(items)-len(decisions)} remaining training quality reviews first")
    result_path = root / "train-freeze.json"
    if result_path.is_file() and not policies:
        policies = base.load_json(result_path)["stratum_policies"]
    keys = {entry["key"] for entry in plan["strata"]}
    require(set(policies) <= keys and all(value in POLICIES for value in policies.values()), "Unexpected training stratum policy")
    summaries, choice = {}, {}
    unresolved = []
    for entry in plan["strata"]:
        key = entry["key"]
        sample = [decisions[row["id"]] for row in entry["review_rows"]]
        failures = Counter(item["reason"] for item in sample if item["decision"] == "reject")
        if failures and key not in policies:
            unresolved.append(key)
        choice[key] = policies.get(key, "retain")
        summaries[key] = {"sample_reviewed": len(sample), "sample_accepted": len(sample)-sum(failures.values()),
                          "sample_rejected_by_reason": dict(failures), "policy": choice[key],
                          "candidate_rows": entry["candidate_rows"], "candidate_hours": entry["candidate_hours"]}
    print(json.dumps(summaries, indent=2), flush=True)
    require(not unresolved, "Set STRATUM_POLICIES for strata with observed failures: " + ", ".join(unresolved))
    decision_sha = checksum([decisions[key] for key in sorted(decisions)])
    frozen_identity = {"plan_id": plan["plan_id"], "train_decisions_sha256": decision_sha, "stratum_policies": choice}
    train_path = root / "PRIVATE-train.jsonl"
    if result_path.exists():
        result = base.load_json(result_path)
        check_object(result, "freeze_id")
        require(all(result[key] == value for key, value in frozen_identity.items()), "Training data already frozen with a different policy")
        manifest_hash(train_path, result["train_sha256"])
        print("Reused frozen training metadata", flush=True)
        return result
    catalogue, _, _ = context(root, cfg)
    candidate_path = catalogue / "PRIVATE-unified-candidates.jsonl"
    manifest_hash(candidate_path, cfg["assembly_manifests"][candidate_path.name])
    rejected_ids = {key for key, item in decisions.items() if item["decision"] == "reject"}
    accepted_ids = {key for key, item in decisions.items() if item["decision"] == "accept"}
    # Reject both variants of the same recording for a speaker or reference failure.
    rejected_bases = {items[key][1]["base_id"] for key in rejected_ids
                      if decisions[key]["reason"] in ("reference_mismatch", "multiple_speakers")}
    removed, removed_samples = Counter(), Counter()
    groups, strata_stats, bases = defaultdict(Counter), defaultdict(Counter), set()
    group_speakers, group_sources = defaultdict(set), defaultdict(set)
    unique_samples = Counter()
    tmp = root / f".train-{uuid.uuid4().hex}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            for i, row in enumerate(base.records(candidate_path), 1):
                if row["split"] != "train":
                    continue
                if i % 2048 == 0:
                    base.ensure_space(root, int(cfg["reserve_gib"] * base.GIB) + 32*1024**2)
                key = stratum(row)
                if row["id"] in rejected_ids or row["base_id"] in rejected_bases:
                    reason = "reviewed_rejection_or_base_conflict"
                elif choice[key] == "exclude":
                    reason = "excluded_stratum"
                elif choice[key] == "reviewed_only" and row["id"] not in accepted_ids:
                    reason = "unreviewed_in_reviewed_only_stratum"
                else:
                    reason = None
                if reason:
                    removed[reason] += 1
                    removed_samples[reason] += row["num_samples"]
                    continue
                row["train_review_stratum"] = key
                row["quality_evidence"] = "individual_human_review" if row["id"] in accepted_ids else "retained_under_sampled_stratum_policy"
                base.write_row(stream, row)
                for counter in (groups[row["group"]], strata_stats[key]):
                    counter["rows"] += 1
                    counter["samples"] += row["num_samples"]
                if row.get("speaker_id"):
                    group_speakers[row["group"]].add(row["speaker_id"])
                else:
                    groups[row["group"]]["unknown_speaker_rows"] += 1
                group_sources[row["group"]].add(row["source_id"])
                if row["base_id"] not in bases:
                    unique_samples[row["corpus"]] += row["num_samples"]
                    bases.add(row["base_id"])
                if i % 50000 == 0:
                    print(f"Training manifest | candidate {i:,}/{cfg['assembly_variant_rows']:,}", flush=True)
        require(all(groups[group]["rows"] > 0 for group in GROUPS), "Training policy leaves an entire required group empty")
        tmp.replace(train_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    result = signed_object({**frozen_identity, "train_sha256": base.file_hash(train_path),
                            "train_rows": sum(counter["rows"] for counter in groups.values()),
                            "unique_train_base_rows": len(bases),
                            "train_by_group": {g: {**dict(c), "hours": c["samples"]/base.SAMPLE_RATE/3600,
                                                   "known_speakers": len(group_speakers[g]), "sources": len(group_sources[g])} for g, c in groups.items()},
                            "unique_train_hours_by_corpus": {g: n/base.SAMPLE_RATE/3600 for g, n in unique_samples.items()},
                            "train_by_stratum": {g: {**dict(c), "hours": c["samples"]/base.SAMPLE_RATE/3600} for g, c in strata_stats.items()},
                            "removed_by_reason": dict(removed), "removed_seconds": {g: n/base.SAMPLE_RATE for g, n in removed_samples.items()},
                            "review_summary": summaries}, "freeze_id")
    base.write_json(result_path, result)
    return result


def diverse_order(rows, cfg, key, limit):
    buckets = defaultdict(list)
    for row in rows:
        buckets[source_key(row)].append(row)
    for values in buckets.values():
        values.sort(key=lambda row: rank(row, cfg, key))
    queue = deque(deque(values) for values in sorted(buckets.values(), key=lambda values: rank(values[0], cfg, key)))
    ordered = []
    while queue and len(ordered) < limit:
        bucket = queue.popleft()
        ordered.append(bucket.popleft())
        if bucket:
            queue.append(bucket)
    return ordered


def create_panel_plan(root, cfg, training):
    path = root / "panel-plan.json"
    if path.exists():
        plan = base.load_json(path)
        check_object(plan, "plan_id")
        require(plan["train_freeze_id"] == training["freeze_id"], "Panel plan belongs to another training freeze")
        return plan
    catalogue, _, _ = context(root, cfg)
    train_path = root / "PRIVATE-train.jsonl"
    manifest_hash(train_path, training["train_sha256"])
    prompts = {reference_hash(row) for row in base.records(train_path)}
    by_group = defaultdict(list)
    for row in base.records(catalogue / "PRIVATE-unified-candidates.jsonl"):
        if row["split"] in HELDOUT:
            row["prompt_seen_in_train"] = reference_hash(row) in prompts
            by_group[row["group"], row["split"], row["condition"]].append(row)
    pools = []
    def add_pool(group, split, condition, tag, rows, target, manual):
        if not target:
            return
        require(len(rows) >= target, f"Insufficient {group}/{split}/{condition}/{tag} evaluation candidates")
        key = f"{group}/{split}/{condition}/{tag}"
        reserve = len(rows) if manual else target
        selected = diverse_order(rows, cfg, key, reserve)
        pools.append({"key": key, "group": group, "split": split, "condition": condition, "tag": tag,
                      "target": target, "manual": manual, "available": len(rows), "rows": selected})
    n = cfg["panel_size_per_group_split"]
    natural = cfg["en_noisy_natural_per_split"]
    require(0 < natural < n, "EN-noisy panel needs both natural and synthetic conditions")
    for split in HELDOUT:
        cv = by_group["FA-clean", split, "clean"]
        seen = [row for row in cv if row["prompt_seen_in_train"]]
        unseen = [row for row in cv if not row["prompt_seen_in_train"]]
        seen_n, unseen_n = min(n//2, len(seen)), min(n-n//2, len(unseen))
        seen_n += min(n-seen_n-unseen_n, len(seen)-seen_n)
        unseen_n += min(n-seen_n-unseen_n, len(unseen)-unseen_n)
        require(seen_n+unseen_n == n, f"Insufficient CV27 {split} candidates")
        add_pool("FA-clean", split, "clean", "seen", seen, seen_n, True)
        add_pool("FA-clean", split, "clean", "unseen", unseen, unseen_n, True)
        add_pool("FA-noisy", split, "synthetic", "all", by_group["FA-noisy", split, "synthetic"], n, False)
        add_pool("EN-clean", split, "clean", "all", by_group["EN-clean", split, "clean"], n, False)
        add_pool("EN-noisy", split, "natural", "all", by_group["EN-noisy", split, "natural"], natural, True)
    plan = signed_object({"train_freeze_id": training["freeze_id"], "train_sha256": training["train_sha256"],
                          "config_sha256": checksum(cfg), "quality_code_sha256": base.file_hash(Path(__file__)),
                          "pools": pools, "paired_en_noisy_per_split": n-natural}, "plan_id")
    base.write_json(path, plan)
    print(f"Panel review plan | {sum(p['target'] for p in pools if p['manual'])} individually reviewed held-out clips required", flush=True)
    return plan


def identity_keys(row):
    return {(key, row[key]) for key in (*base.SPLIT_KEYS, "base_id") if row.get(key)}


def finalise(root, cfg):
    catalogue, reader, noise = context(root, cfg)
    training = base.load_json(root / "train-freeze.json")
    check_object(training, "freeze_id")
    plan = plan_for_stage(root, "panels")
    require(plan["train_freeze_id"] == training["freeze_id"], "Panel plan differs from training freeze")
    decisions = decisions_for(root, plan, "panels")
    selected = []
    for pool in plan["pools"]:
        rows = [row for row in pool["rows"] if decisions.get(row["id"], {}).get("decision") == "accept"] if pool["manual"] else pool["rows"]
        require(len(rows) >= pool["target"], f"Complete individual review for {pool['key']}")
        selected.extend({**row, "panel_review_evidence": "individual_human_review" if pool["manual"] else "official_reference_and_verified_audio"}
                        for row in rows[:pool["target"]])
    paired = {}
    for split in HELDOUT:
        clean = [row for row in selected if row["group"] == "EN-clean" and row["split"] == split]
        clean.sort(key=lambda row: rank(row, cfg, f"paired/{split}"))
        paired.update({row["base_id"]: row for row in clean[:plan["paired_en_noisy_per_split"]]})
    for row in base.records(catalogue / "PRIVATE-unified-candidates.jsonl"):
        if row["group"] == "EN-noisy" and row["condition"] == "synthetic" and row["base_id"] in paired:
            clean = paired[row["base_id"]]
            require(row["split"] == clean["split"] and reference_hash(row) == reference_hash(clean), "Synthetic/clean pair differs")
            selected.append({**row, "prompt_seen_in_train": clean["prompt_seen_in_train"],
                             "panel_review_evidence": "paired_official_reference_and_verified_noise", "paired_clean_id": clean["id"]})
    n = cfg["panel_size_per_group_split"]
    coverage = Counter((row["group"], row["split"]) for row in selected)
    require(all(coverage[group, split] == n for group in GROUPS for split in HELDOUT), "Incomplete fixed panel coverage")
    require(len({row["id"] for row in selected}) == len(selected), "Duplicate panel ID")
    selected.sort(key=lambda row: (row["split"], row["group"], row["condition"], rank(row, cfg, "final")))
    keys = {split: set().union(*(identity_keys(row) for row in selected if row["split"] == split)) for split in HELDOUT}
    require(not keys["dev"] & keys["test"], "Known Dev/Test identities overlap")
    train_path = root / "PRIVATE-train.jsonl"
    manifest_hash(train_path, training["train_sha256"])
    heldout_keys = keys["dev"] | keys["test"]
    count = 0
    for row in base.records(train_path):
        require(row["split"] == "train" and not identity_keys(row) & heldout_keys, "Known Train/held-out identity overlap")
        count += 1
    require(count == training["train_rows"], "Frozen Train row count differs")
    panel_stats = defaultdict(Counter)
    for i, row in enumerate(selected, 1):
        _, sha, evidence = render_checked(reader, row, noise)
        if row["id"] in decisions:
            require(decisions[row["id"]]["decision"] == "accept" and decisions[row["id"]]["rendered_waveform_sha256"] == sha,
                    "Reviewed evaluation audio differs from the accepted playback")
        row.update(eval_waveform_sha256=sha, reference_sha256=reference_hash(row), eval_noise_measurement=evidence)
        stat = panel_stats[row["group"], row["split"], row["condition"]]
        stat["rows"] += 1
        stat["samples"] += row["num_samples"]
        stat["seen_prompt" if row["prompt_seen_in_train"] else "unseen_prompt"] += 1
        if row["panel_review_evidence"] == "individual_human_review":
            stat["individually_reviewed"] += 1
        if not row.get("speaker_id"):
            stat["unknown_speaker_rows"] += 1
        if i % 32 == 0 or i == len(selected):
            print(f"Panel audio verification {i}/{len(selected)}", flush=True)
    out = root / f"freeze-{uuid.uuid4().hex[:12]}"
    out.mkdir()
    manifests = {"PRIVATE-train.jsonl": training["train_sha256"]}
    for split in HELDOUT:
        path = out / f"PRIVATE-{split}.jsonl"
        assembly.write_rows(path, (row for row in selected if row["split"] == split))
        manifests[path.name] = base.file_hash(path)
    shutil.copyfile(catalogue / "PRIVATE-noise.jsonl", out / "PRIVATE-noise.jsonl")
    manifests["PRIVATE-noise.jsonl"] = base.file_hash(out / "PRIVATE-noise.jsonl")
    panels = {group: {split: {condition: {**dict(stat), "hours": stat["samples"]/base.SAMPLE_RATE/3600}
                              for (g, s, condition), stat in panel_stats.items() if g == group and s == split}
                      for split in HELDOUT} for group in GROUPS}
    report = signed_object({"assembly_report_sha256": cfg["assembly_report_sha256"], "train_freeze_id": training["freeze_id"],
                            "quality_config_sha256": checksum(cfg), "quality_code_sha256": base.file_hash(Path(__file__)),
                            "panel_plan_id": plan["plan_id"], "training": training,
                            "panel_review_decisions_sha256": checksum([decisions[key] for key in sorted(decisions)]),
                            "panel_stats": panels, "panel_target_per_group_split": n,
                            "manual_panel_accepted": sum(item["decision"] == "accept" for item in decisions.values()),
                            "manual_panel_rejected_by_reason": dict(Counter(item["reason"] for item in decisions.values() if item["decision"] == "reject")),
                            "manifests": manifests, "known_exact_identity_splits_disjoint": True,
                            "global_split_frozen": True, "ready_for_tokenizer": True, "test_scored": False,
                            "prompt_policy": cfg["prompt_policy"], "review_scope": [
                                "Training is retained under explicit sampled-stratum policy; remaining unreviewed train recordings are not individually human-certified.",
                                "All selected CV27-clean and GigaSpeech-natural evaluation clips were individually reviewed. Curated LibriSpeech and Neyshekar references were retained and every fixed panel waveform was checked, including deterministic synthetic noise.",
                                "Unseen prompt means exact normalized reference absent from the final Train manifest. CV27 sets are balanced by this status where the pool permits; report WER separately by prompt status and noise condition.",
                                "Known release-scoped speaker and source IDs and exact audio hashes are disjoint. GigaSpeech speaker IDs, cross-corpus speaker identities, historical exposure and re-encoded/trimmed duplicates remain limited.",
                                "The panels are bounded fixed benchmarks; report error/reference counts and uncertainty. No ASR model was run or tuned on Dev or Test." ]}, "data_freeze_id")
    base.write_json(out / "data-freeze.json", report)
    print(json.dumps({"data_freeze_id": report["data_freeze_id"], "train_by_group": training["train_by_group"],
                      "panel_stats": panels, "ready_for_tokenizer": True}, indent=2), flush=True)
    print(f"Share only aggregate report: {out / 'data-freeze.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=("prepare", "batch", "record", "status", "train-freeze", "finalize"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--assembly-config", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--assembly-override", default="")
    parser.add_argument("--libri-override", default="")
    parser.add_argument("--stage", choices=("train", "panels"), default="train")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--responses", default="{}")
    parser.add_argument("--policies", default="{}")
    args = parser.parse_args()
    cfg = base.load_json(args.config)
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        catalogue = initialize_sources(root, args.inputs, cfg, base.load_json(args.assembly_config), base.load_json(args.policy),
                                       args.assembly_override, args.libri_override)
        restore_review(root, args.inputs, cfg)
        training_plan(root, catalogue, cfg)
        status(root, "train")
    elif args.action == "batch":
        require(1 <= args.batch_size <= 32, "Review batch size must be between 1 and 32")
        render_batch(root, cfg, args.stage, args.batch_size)
    elif args.action == "record":
        require(args.batch is not None, "Missing rendered review batch")
        record_batch(root, cfg, args.batch, json.loads(args.responses))
    elif args.action == "status":
        status(root, args.stage)
    elif args.action == "train-freeze":
        training = freeze_training(root, cfg, json.loads(args.policies))
        create_panel_plan(root, cfg, training)
        status(root, "panels")
    else:
        finalise(root, cfg)


if __name__ == "__main__":
    main()
