"""Kaggle-only recovery: freeze a NEW pilot from complete cached source clips.

No network, no quota increase, no old split edits, no decoding or training.
"""
import argparse
import fcntl
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import platform
import signal
import subprocess
import time
import tarfile

from acquire import AcquisitionStop, CacheBoundary, RangeReader, ScanLimit, metadata_snapshot, utc
from pipeline import CONFIG, ROOT, dump, jsonl, plan, read, rows, sha


def members(reader, config):
    with gzip.GzipFile(fileobj=reader, mode='rb') as zipped:
        limited = ScanLimit(zipped, config['prefix_inspection']['uncompressed_scan_cap_bytes'])
        with tarfile.open(fileobj=limited, mode='r|') as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if path.is_absolute() or '..' in path.parts or member.issym() or member.islnk():
                    raise AcquisitionStop('Unsafe cached archive member')
                yield archive, member


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--ledgers', type=Path)
    args = parser.parse_args()
    if platform.system() != 'Linux' or not Path('/kaggle/working').is_dir():
        raise RuntimeError('Cache processing is Kaggle-only')
    private = args.run / 'private'
    config = read(private / 'config.json')
    if config != read(CONFIG):
        raise RuntimeError('Use the exact new pushed profile and a fresh run')
    actual = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != (args.run / 'project-commit.txt').read_text().strip():
        raise RuntimeError('Project SHA changed')
    for relative, expected in read(private / 'implementation-lock.json').items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError('Implementation changed after run initialization')
    destination = private / 'acquisition'
    destination.mkdir(exist_ok=False)
    clips = destination / 'clips'
    clips.mkdir()
    settings = config['prefix_inspection']
    cache = Path(settings['cache_root'])
    if not (cache / 'ledger.jsonl').is_file():
        raise RuntimeError('Restore the original private cache and ledger; no new download is allowed')
    lockfile = (cache / 'acquisition.lock').open('a')
    fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def expired(signum, frame):
        raise AcquisitionStop('Cache recovery wall-time cap reached')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(settings['wall_seconds'])
    evidence = read(CONFIG.parent / 'user-access-evidence-v1.json')
    ledger_before = sha(cache / 'ledger.jsonl')
    readers = []
    def reader():
        value = RangeReader(cache, settings, evidence, '', config['api_probe'], cache_only=True)
        readers.append(value)
        return value
    report = dict(gate_2='OPEN', mode='cache-only-availability-before-split',
                  scope='complete cached members joined to full bounded train.tsv BEFORE seeded metadata sampling; availability-biased, not uniform corpus sampling',
                  prior_transfer_history_complete=False, audio_decoded=False, training=False,
                  augmentation=False, selected_audio_complete=False, full_archive_checksum_verified=False)
    acquired, available, pool = [], {}, None
    inventory_bytes = 0
    root = config['source']['release'] + '/fa'
    try:
        discovery = reader()
        try:
            for archive, member in members(discovery, config):
                if not member.isfile():
                    continue
                if member.name == root + '/train.tsv':
                    if pool is not None:
                        raise AcquisitionStop('Duplicate source TSV')
                    with archive.extractfile(member) as stream:
                        snapshot, _, header = metadata_snapshot(stream, config,
                            destination / 'source-pool.jsonl', diagnostics=report, expected_size=member.size)
                    pool = {r['path']: r for r in snapshot}
                    discovery.phase = 'audio'
                    continue
                name = PurePosixPath(member.name).name
                if pool is None or member.name != root + '/clips/' + name or not name.endswith('.mp3'):
                    continue
                if not 0 < member.size <= config['limits']['per_clip_bytes']:
                    continue
                if name in available:
                    raise AcquisitionStop('Duplicate cached source clip')
                digest = hashlib.sha256()
                with archive.extractfile(member) as stream:
                    remaining = member.size
                    while remaining:
                        block = stream.read(min(65536, remaining))
                        if not block:
                            raise AcquisitionStop('Truncated cached member')
                        digest.update(block)
                        remaining -= len(block)
                # A member is eligible ONLY after its entire body was verified.
                record = dict(path=name, bytes=member.size, original_sha256=digest.hexdigest())
                inventory_bytes += len(json.dumps(record).encode()) + 1
                if inventory_bytes > config['limits']['metadata_bytes']:
                    raise AcquisitionStop('Cached member inventory exceeds bounded metadata budget')
                available[name] = record
        except CacheBoundary:
            report['cache_prefix_end'] = discovery.position
        if pool is None:
            raise AcquisitionStop('Complete bounded source metadata is absent from cache')
        source_hash = report['metadata_source_sha256']
        jsonl(destination / 'cached-member-inventory.jsonl', [available[name] for name in sorted(available)])
        # Replay the same cached TSV, joining ALL complete cached clip names
        # before bottom-hash speaker/clip sampling. No additional network bytes.
        joined = destination / 'available-source'
        joined.mkdir()
        metadata_reader = reader()
        snapshot = None
        for archive, member in members(metadata_reader, config):
            if member.isfile() and member.name == root + '/train.tsv':
                with archive.extractfile(member) as stream:
                    snapshot, _, _ = metadata_snapshot(stream, config,
                        joined / 'source-pool.jsonl', diagnostics=report,
                        expected_size=member.size, eligible_paths=available)
                break
        if snapshot is None:
            raise AcquisitionStop('Complete source metadata could not be replayed')
        if report['metadata_source_sha256'] != source_hash:
            raise AcquisitionStop('Source metadata changed during cache replay')
        snapshot = [dict(row, bytes=available[row['path']]['bytes'],
                         original_sha256=available[row['path']]['original_sha256']) for row in snapshot]
        jsonl(destination / 'available-metadata.jsonl', snapshot)
        report.update(metadata_rows=len(snapshot), metadata_speakers=len({r['client_id'] for r in snapshot}),
                      complete_available_clips=len(available), source_pool_rows=len(pool),
                      availability_before_metadata_sampling=True)
        print(f'Cache: {len(available)} فایل کامل بررسی شد؛ پس از تطبیق با کل train.tsv و نمونه‌گیری ثابت، {len(snapshot)} کلیپ و {report["metadata_speakers"]} گوینده؛ اکنون split پیش از decode بررسی/فریز می‌شود.', flush=True)
        metadata = destination / 'available-metadata.jsonl'
        receipt = dict(dataset_id=config['source']['dataset_id'], release=config['source']['release'], locale='fa',
            terms_accepted_at=None, access_verified_at=utc(), access_basis='official_api_and_verified_range_cache',
            official_subset_route='complete cached member inventory before NEW split freeze; no network',
            route_evidence='private/acquisition/available-metadata.jsonl and unchanged cache ledger',
            metadata_sha256=sha(metadata), subset_origin_checksum=sha(metadata), checksum_scope='metadata snapshot',
            source_archive_api_sha256=evidence['archive_sha256_reported_by_api'],
            source_metadata_member=root + '/train.tsv', source_metadata_sha256=report['metadata_source_sha256'],
            source_metadata_rows=report['metadata_source_rows_scanned'], metadata_sampling=report['metadata_sampling'])
        receipt_file = destination / 'access-receipt.json'
        dump(receipt_file, receipt)
        plan(argparse.Namespace(run=args.run, metadata=metadata, receipt=receipt_file, ledgers=args.ledgers))
        selected = {r['source_id']: r for r in rows(private / 'selection.jsonl')}
        replay = reader()
        replay.phase = 'audio'
        for archive, member in members(replay, config):
            name = PurePosixPath(member.name).name
            if not member.isfile() or name not in selected or member.name != root + '/clips/' + name:
                continue
            target = clips / name
            with archive.extractfile(member) as stream, target.open('xb') as output:
                remaining = member.size
                while remaining:
                    block = stream.read(min(65536, remaining))
                    if not block:
                        raise AcquisitionStop('Truncated cached copy')
                    output.write(block)
                    remaining -= len(block)
            if sha(target) != selected[name]['original_sha256']:
                raise AcquisitionStop('Cache inventory/copy hash mismatch')
            acquired.append(dict(source_id=name, bytes=member.size, sha256=sha(target)))
            if len(acquired) == len(selected):
                break
        if len(acquired) != len(selected):
            raise AcquisitionStop('Cache did not reproduce frozen selection')
        report.update(selected_audio_complete=True, selected_clips=len(selected))
    except Exception as error:
        report.update(error_type=type(error).__name__, reason=str(error)
                      if isinstance(error, (AcquisitionStop, ValueError)) else 'Cache recovery failed; see private log')
    finally:
        signal.alarm(0)
        report.update(archive_body_bytes_this_attempt=sum(r.network_bytes for r in readers),
                      cached_body_bytes_reused=sum(r.cached_bytes for r in readers),
                      storage_requests=sum(r.asset_requests for r in readers), api_requests=0,
                      received_transport_uncertain=False, acquired_clips=len(acquired),
                      cache_ledger_sha256=sha(cache / 'ledger.jsonl'), cache_ledger_unchanged=ledger_before == sha(cache / 'ledger.jsonl'))
        if (report['archive_body_bytes_this_attempt'] or report['storage_requests'] or
                not report['cache_ledger_unchanged']):
            report.update(selected_audio_complete=False, reason='Cache-only invariant violated; preserve evidence')
        if readers:
            report['persistent_charged_bytes'] = readers[0].charged()
        for value in readers:
            value.close()
        jsonl(destination / 'acquired-clips.jsonl', acquired)
        dump(args.run / 'review/acquisition-summary.json', report)
        fcntl.flock(lockfile, fcntl.LOCK_UN)
        lockfile.close()
    print(f'Cache-only: {len(acquired)} صوت محفوظ؛ دریافت تازه={report["archive_body_bytes_this_attempt"]} بایت؛ gate باز است.', flush=True)
    if not report['selected_audio_complete']:
        print('توقف: ' + report.get('reason', 'Insufficient cached evidence'), flush=True)
        raise SystemExit(2)


if __name__ == '__main__':
    main()
