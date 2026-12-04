"""Bounded CV27 stage reusing the existing authenticated Range/cache protocol."""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

from common import ROOT, budget, complete, read, stage, write


def choose_sources(selected, raw_rows, cfg):
    """Apply the same vote and balanced-source policy at checkpoints/finalize."""
    groups = {}
    for row in selected:
        raw = raw_rows[row["path"]]
        if int(raw.get("up_votes", 0)) >= cfg["source"]["minimum_votes"] and int(raw.get("down_votes", 0)) == 0:
            groups.setdefault(row["client_id"], []).append(row)
    chosen = []
    for index in range(cfg["source"]["per_speaker"]):
        for speaker in groups:
            if index < len(groups[speaker]) and len(chosen) < cfg["source"]["maximum_clips"]:
                chosen.append(groups[speaker][index])
    return chosen


def acquire(run):
    with stage(run, "acquisition") as execute:
        if not execute:
            return
        sys.path.insert(0, str(ROOT / "scripts/surt_pilot"))
        from access import Probe, clean_key, identity_matches
        from acquire import AcquisitionStop, CacheBoundary, RangeReader, metadata_snapshot
        from cache_subset import members
        cfg = read(run / "config.json")
        legacy = copy.deepcopy(read(ROOT / "configs/surt_pilot/pilot-v1.json"))
        legacy["seed"] = cfg["seed"]
        evidence = read(ROOT / "configs/surt_pilot/user-access-evidence-v1.json")
        settings = legacy["prefix_inspection"]
        settings["cache_root"] = cfg["acquisition"]["cache_root"]
        cache = Path(settings["cache_root"])
        cache.mkdir(parents=True, exist_ok=True)
        destination = run / "acquisition"
        destination.mkdir()
        report = dict(dataset_id=evidence["dataset_id"], release=legacy["source"]["release"],
                      selection_seed=cfg["seed"],
                      authenticated_access_confirmed=False, whole_archive_checksum_verified=False,
                      full_archive_downloaded=False, cache_prefix_limited=True,
                      available_clip_sampling="availability before seeded speaker/clip selection; not uniform CV27")
        def timeout(signum, frame):
            raise AcquisitionStop("Bounded acquisition wall time exhausted")
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(cfg["acquisition"]["seconds"])
        key = clean_key(os.environ.pop("MDC_API_KEY", ""))
        api_settings = dict(legacy["api_probe"], requests=1 + cfg["acquisition"]["retry_429"])
        probe = Probe(key, api_settings, retain_download_url=True)
        readers = []
        try:
            report["step"] = "official_api"
            # Same empty authenticated POST and identity checks as proven pilot.
            for attempt in range(api_settings["requests"]):
                result = probe.call(api_settings["base_url"] + "/datasets/" + evidence["dataset_id"] + "/download", authenticated=True)
                report["api"] = result
                if result.get("http_status") != 429 or attempt == api_settings["requests"] - 1:
                    break
                delay = result.get("retry_after_seconds", cfg["acquisition"]["backoff_seconds"] * 2**attempt)
                if delay > cfg["acquisition"]["maximum_backoff_seconds"]:
                    raise AcquisitionStop("Retry-After exceeds bounded backoff; stop instead of retrying early")
                time.sleep(delay)
            if result.get("http_status") != 200:
                raise AcquisitionStop(f"Official API HTTP={result.get('http_status')}; authenticated access not confirmed")
            if not identity_matches(result, evidence):
                raise AcquisitionStop("Official API archive filename/size/checksum differs from pinned evidence")
            if not probe.download_url:
                raise AcquisitionStop("Official API returned no usable signed download URL")
            report["authenticated_access_confirmed"] = True
            budget(run, legacy["limits"]["audio_import_bytes"])
            with (cache / "acquisition.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                reader = RangeReader(cache, settings, evidence, key, api_settings)
                reader.url = probe.download_url  # reuse signed URL only in memory
                baseline = reader.charged()
                report["charged_bytes_before"] = baseline
                # Both limits include persistent reservations. Reuse verified
                # prefix blocks; never reset the ledger or exceed the old cap.
                reader.settings = dict(settings, archive_transport_cap_bytes=min(
                    settings["archive_transport_cap_bytes"], baseline + cfg["acquisition"]["new_bytes_per_command"]))
                report.update(invocation_reservation_limit_bytes=cfg["acquisition"]["new_bytes_per_command"],
                              cumulative_reservation_limit_bytes=settings["archive_transport_cap_bytes"],
                              effective_reservation_limit_bytes=reader.settings["archive_transport_cap_bytes"])
                readers.append(reader)
                original_session = reader.session

                class Retry429Session:
                    def get(self, url, **kwargs):
                        for attempt in range(1 + cfg["acquisition"]["retry_429"]):
                            response = original_session.get(url, **kwargs)
                            if response.status_code != 429 or attempt == cfg["acquisition"]["retry_429"]:
                                return response
                            retry_after = response.headers.get("Retry-After", "")
                            response.close()  # never consume arbitrary error bodies
                            delay = int(retry_after) if retry_after.isdigit() else cfg["acquisition"]["backoff_seconds"] * 2**attempt
                            if delay > cfg["acquisition"]["maximum_backoff_seconds"]:
                                raise AcquisitionStop("Storage Retry-After exceeds backoff budget")
                            time.sleep(delay)
                            amount = settings["range_block_bytes"]
                            if reader.charged() + amount > reader.settings["archive_transport_cap_bytes"]:
                                raise AcquisitionStop("Retry reservation reaches persistent transfer cap")
                            reader.event(dict(kind="retry_429_reservation", charged_bytes=amount))
                        raise AssertionError("Unreachable")

                    def close(self):
                        original_session.close()

                reader.session = Retry429Session()
                available, metadata_seen = {}, False
                discovery = destination / "discovery"
                discovery.mkdir()
                root = legacy["source"]["release"] + "/fa"
                last_check_position = None

                def enough_sources():
                    """Replay only cached metadata; never request audio here."""
                    check = destination / f"availability-{len(available):06d}"
                    check.mkdir()
                    probe_cfg = copy.deepcopy(legacy)
                    probe_cfg["limits"]["speakers"] = cfg["source"]["maximum_clips"]
                    probe_cfg["limits"]["clips_per_speaker"] = cfg["source"]["per_speaker"]
                    cached = RangeReader(cache, settings, evidence, "", api_settings, cache_only=True)
                    candidates = []
                    try:
                        for archive, member in members(cached, probe_cfg):
                            if member.isfile() and member.name == root + "/train.tsv":
                                with archive.extractfile(member) as stream:
                                    candidates, _, _ = metadata_snapshot(stream, probe_cfg, check / "pool.jsonl",
                                        expected_size=member.size, eligible_paths=available)
                                break
                    except AcquisitionStop as error:
                        if str(error) != "Complete source metadata contains no usable records after eligibility filtering":
                            raise
                    finally:
                        cached.close()
                    chosen = []
                    if candidates:
                        raw = {r["path"]: r for r in map(json.loads, (check / "source-rows.jsonl").read_text().splitlines())}
                        chosen = choose_sources(candidates, raw, cfg)
                    speakers = len({r["client_id"] for r in chosen})
                    ready = len(chosen) >= cfg["source"]["maximum_clips"] and speakers >= cfg["source"]["minimum_speakers"]
                    write(check / "availability.json", dict(complete_members=len(available),
                          selected_clips=len(chosen), selected_speakers=speakers, ready=ready))
                    print(f'CV27 bounded prefix: {len(available)} complete members; '
                          f'{len(chosen)} eligible clips / {speakers} speakers; ready={ready}', flush=True)
                    return ready

                report["step"] = "bounded_archive_scan"
                try:
                    for archive, member in members(reader, legacy):
                        if not member.isfile():
                            continue
                        if member.name == root + "/train.tsv":
                            if metadata_seen:
                                raise AcquisitionStop("Duplicate TSV")
                            with archive.extractfile(member) as stream:
                                metadata_snapshot(stream, legacy, discovery / "pool.jsonl", diagnostics=report, expected_size=member.size)
                            metadata_seen = True
                            reader.phase = "audio"
                            continue
                        name = Path(member.name).name
                        if not metadata_seen or member.name != root + "/clips/" + name or not name.endswith(".mp3"):
                            continue
                        if not 0 < member.size <= legacy["limits"]["per_clip_bytes"]:
                            continue
                        if name in available:
                            raise AcquisitionStop("Duplicate archive clip")
                        with archive.extractfile(member) as stream:
                            digest, remaining = hashlib.sha256(), member.size
                            while remaining:
                                block = stream.read(min(65536, remaining))
                                if not block:
                                    raise AcquisitionStop("Incomplete archive member")
                                digest.update(block)
                                remaining -= len(block)
                        available[name] = dict(bytes=member.size, original_sha256=digest.hexdigest())
                        if (len(available) >= cfg["source"]["maximum_clips"] and
                                (last_check_position is None or reader.position - last_check_position >= 8 * 1024**2)):
                            last_check_position = reader.position
                            if enough_sources():
                                report["prefix_stop"] = "Sufficient verified eligible sources; stopped before transport cap"
                                break
                except AcquisitionStop as error:
                    # Exhaustion of the verified bounded prefix is expected.
                    # A malformed transport is NOT a successful access receipt.
                    report["prefix_stop"] = str(error)
                    if str(error) in ("Persistent archive transport reservation cap reached; no full download",
                                      "Retry reservation reaches persistent transfer cap"):
                        report["limiting_budget"] = (
                            "cumulative" if reader.charged() + settings["range_block_bytes"] > settings["archive_transport_cap_bytes"]
                            else "invocation")
                    if reader.transport_uncertain or str(error) not in (
                        "Persistent archive transport reservation cap reached; no full download",
                        "Retry reservation reaches persistent transfer cap"):
                        raise
                finally:
                    # Preserve useful progress even when scanning raises before
                    # selection. No credentials or signed URL enter this report.
                    report.update(metadata_member_seen=metadata_seen,
                                  complete_available_clips=len(available),
                                  network_bytes=reader.network_bytes, cached_bytes=reader.cached_bytes,
                                  charged_bytes_after=reader.charged(),
                                  transport_uncertain=reader.transport_uncertain)
                if not metadata_seen or not available:
                    limit = report.get("limiting_budget", "unknown")
                    raise AcquisitionStop(f"No usable bounded source pool: complete TSV={metadata_seen}, "
                                          f"complete audio members={len(available)}, limiting budget={limit}; "
                                          "preserve cache/ledger and inspect progress before any new download")
                report.update(network_bytes=reader.network_bytes, cached_bytes=reader.cached_bytes,
                              charged_bytes_before=baseline, charged_bytes_after=reader.charged(),
                              complete_available_clips=len(available),
                              prior_transfer_history_complete=False)
                # Replay verified cache; join all complete members BEFORE
                # speaker sampling, as in proven pilot cache_subset.py.
                joined = destination / "joined"
                report["step"] = "cached_metadata_join"
                joined.mkdir()
                metadata_reader = RangeReader(cache, settings, evidence, "", api_settings, cache_only=True)
                readers.append(metadata_reader)
                legacy["limits"]["speakers"] = cfg["source"]["maximum_clips"]
                legacy["limits"]["clips_per_speaker"] = cfg["source"]["per_speaker"]
                selected = None
                for archive, member in members(metadata_reader, legacy):
                    if member.isfile() and member.name == root + "/train.tsv":
                        with archive.extractfile(member) as stream:
                            selected, _, _ = metadata_snapshot(stream, legacy, joined / "pool.jsonl",
                                expected_size=member.size, eligible_paths=available)
                        break
                if selected is None:
                    raise AcquisitionStop("Metadata replay failed")
                # Reliable transcripts: inspect original retained vote columns.
                raw_rows = {r["path"]: r for r in map(__import__("json").loads,
                            (joined / "source-rows.jsonl").read_text().splitlines())}
                report["step"] = "source_selection"
                chosen = choose_sources(selected, raw_rows, cfg)
                report.update(chosen_clips=len(chosen), chosen_speakers=len({r["client_id"] for r in chosen}),
                              required_clips=cfg["source"]["minimum_clips"], required_speakers=cfg["source"]["minimum_speakers"])
                if report["chosen_clips"] < report["required_clips"] or report["chosen_speakers"] < report["required_speakers"]:
                    raise AcquisitionStop(f"Bounded pool has {report['chosen_clips']} clips/{report['chosen_speakers']} speakers; "
                                          f"requires {report['required_clips']} clips/{report['required_speakers']} speakers")
                clips = destination / "clips"
                clips.mkdir()
                pending = {r["path"]: r for r in chosen}
                copying = RangeReader(cache, settings, evidence, "", api_settings, cache_only=True)
                copying.phase = "audio"
                readers.append(copying)
                records = []
                report["step"] = "copy_verified_cached_sources"
                for archive, member in members(copying, legacy):
                    name = Path(member.name).name
                    if member.isfile() and member.name == root + "/clips/" + name and name in pending:
                        with archive.extractfile(member) as stream:
                            data = stream.read(member.size)
                        if len(data) != member.size or hashlib.sha256(data).hexdigest() != available[name]["original_sha256"]:
                            raise AcquisitionStop("Cached clip integrity mismatch")
                        target = clips / name
                        target.write_bytes(data)
                        row = pending.pop(name)
                        records.append(dict(row, **available[name], audio=str(target),
                                            source_id=name[:-4], speaker=hashlib.sha256(("cv-client:" + row["client_id"]).encode()).hexdigest(),
                                            original_metadata=raw_rows[name]))
                    if not pending:
                        break
                if pending:
                    raise AcquisitionStop("Selected complete cached clips could not be replayed")
                write(destination / "sources.json", records)
                report.update(source_clips=len(records), source_speakers=len({r["speaker"] for r in records}),
                              copied_source_bytes=sum(r["bytes"] for r in records),
                              cache_ledger_sha256=__import__("common").sha256(cache / "ledger.jsonl"))
                write(destination / "report.json", report)
                complete(run, "acquisition", report,
                         [p for p in destination.rglob("*") if p.is_file()])
        except AcquisitionStop as error:
            report.update(error_type=type(error).__name__, reason=str(error))
            raise
        finally:
            signal.alarm(0)
            for reader in readers:
                reader.close()
            probe.close()
            key = None
            if not (destination / "report.json").exists():
                write(destination / "blocked-status.json", report)
