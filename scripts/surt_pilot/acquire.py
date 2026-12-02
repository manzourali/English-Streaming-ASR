"""Kaggle-only bounded sequential Range acquisition; never full-corpus download.

Host Python does authenticated IO and copies MP3 bytes. No audio decoding,
features, token fitting, augmentation, model loading or training here.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import signal
import subprocess
import tarfile
import time

from access import Probe, clean_key, identity_matches
from pipeline import CONFIG, ROOT, dump, hashed, jsonl, plan, read, rows, safe_name, sha


class AcquisitionStop(RuntimeError):
    pass


class CacheBoundary(AcquisitionStop):
    """The contiguous verified cache ended; never a network permission."""


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


class RangeReader:
    def __init__(self, cache, settings, evidence, key, api_settings, session=None, cache_only=False):
        self.cache = cache
        self.settings = settings
        self.evidence = evidence
        self.key = key
        self.cache_only = cache_only
        self.api_settings = api_settings
        self.position = 0
        self.buffer = bytearray()
        self.phase = 'metadata'
        self.network_bytes = 0
        self.cached_bytes = 0
        self.asset_requests = 0
        self.api_report = None
        self.url = None
        self.probe = None
        self.transport_uncertain = False
        if session is None:
            import requests
            self.session = requests.Session()
            self.client_version = requests.__version__
        else:
            self.session = session
            self.client_version = 'injected-unit-fixture'
        if cache_only and not (cache / 'ledger.jsonl').is_file():
            raise AcquisitionStop('Cache-only mode requires the existing cache and ledger; no download or accounting reset')
        cache.mkdir(parents=True, exist_ok=True)
        self.ledger = cache / 'ledger.jsonl'
        if not self.ledger.exists():
            if any(path.name != 'acquisition.lock' for path in cache.iterdir()):
                raise AcquisitionStop('Cache exists without its transfer ledger; restore the ledger, do not reset accounting')
            with self.ledger.open('x') as stream:
                stream.write(json.dumps(dict(kind='historical_minimum',
                    charged_bytes=settings['prior_archive_body_bytes_minimum'],
                    complete_history=False, timestamp=utc())) + '\n')
        history = rows(self.ledger)
        if (not history or history[0].get('kind') != 'historical_minimum' or
                history[0].get('charged_bytes', -1) < settings['prior_archive_body_bytes_minimum'] or
                any(type(row.get('charged_bytes')) is not int or row['charged_bytes'] < 0 for row in history)):
            raise AcquisitionStop('Transfer ledger incomplete or invalid; preserve it for review')

    def event(self, value):
        value = dict(value, timestamp=utc())
        with self.ledger.open('a') as stream:
            stream.write(json.dumps(value, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def charged(self):
        return sum(row.get('charged_bytes', 0) for row in rows(self.ledger))

    def _url(self):
        if self.url is None:
            self.probe = Probe(self.key, self.api_settings, retain_download_url=True)
            endpoint = self.api_settings['base_url'] + '/datasets/' + self.evidence['dataset_id'] + '/download'
            self.api_report = self.probe.call(endpoint, authenticated=True)
            if self.api_report.get('http_status') != 200:
                status = self.api_report.get('http_status')
                raise AcquisitionStop(f'Official API HTTP={status}; no retry. 429 is a quota/rate limit, not proof of an invalid key.')
            if not identity_matches(self.api_report, self.evidence) or self.probe.download_url is None:
                raise AcquisitionStop('Official archive identity changed or signed URL absent; do not alter pins to bypass')
            self.url = self.probe.download_url
        return self.url

    def _fetch(self):
        start = self.position
        amount = min(self.settings['range_block_bytes'], self.evidence['archive_size_bytes'] - start)
        if amount <= 0:
            return False
        if self.phase == 'metadata' and start + amount > self.settings['metadata_prefix_bytes']:
            raise AcquisitionStop('16MiB metadata-prefix boundary reached before a usable metadata pool')
        directory = self.cache / self.evidence['archive_sha256_reported_by_api']
        if self.cache_only and not directory.is_dir():
            raise CacheBoundary('Verified contiguous cache ended')
        directory.mkdir(exist_ok=True)
        target = directory / f'{start:012d}-{amount}.bin'
        index = target.with_suffix('.json')
        if target.exists() or index.exists():
            if not (target.is_file() and index.is_file()) or target.is_symlink() or index.is_symlink():
                raise AcquisitionStop('Incomplete/unsafe cache block; preserve it, do not overwrite')
            metadata = read(index)
            if metadata != dict(offset=start, bytes=amount, sha256=sha(target)) or target.stat().st_size != amount:
                raise AcquisitionStop('Cache hash/size mismatch; preserve evidence')
            chunk = target.read_bytes()
            self.cached_bytes += len(chunk)
        else:
            if self.cache_only:
                raise CacheBoundary('Verified contiguous cache ended; no request/reservation made')
            if self.charged() + amount > self.settings['archive_transport_cap_bytes']:
                raise AcquisitionStop('Persistent archive transport reservation cap reached; no full download')
            # Reserve BEFORE the request. Failed/partial requests retain their
            # charge, preventing restart from silently refunding bytes.
            self.event(dict(kind='reservation', offset=start, charged_bytes=amount))
            url = self._url()
            self.asset_requests += 1
            try:
                with self.session.get(url, headers={'Range': f'bytes={start}-{start + amount - 1}',
                                      'Accept-Encoding': 'identity'}, stream=True,
                                      allow_redirects=False, timeout=30) as response:
                    expected = f'bytes {start}-{start + amount - 1}/{self.evidence["archive_size_bytes"]}'
                    if (response.status_code != 206 or response.headers.get('Content-Range') != expected or
                            response.headers.get('Content-Length') != str(amount) or
                            response.headers.get('Content-Encoding', 'identity').lower() not in ('', 'identity')):
                        self.transport_uncertain = True
                        raise AcquisitionStop('Range status/length/total/encoding mismatch; body not read, no retry')
                    data = bytearray()
                    partial = directory / f'partial-{start}-{time.time_ns()}.bin'
                    with partial.open('xb') as output:
                        while len(data) < amount:
                            block = response.raw.read(min(65536, amount - len(data)), decode_content=False)
                            if not block:
                                raise AcquisitionStop('Truncated Range body; partial cache and reservation preserved')
                            self.network_bytes += len(block)
                            output.write(block)
                            data.extend(block)
                    # Destination is created exclusively; no overwritten cache.
                    chunk = bytes(data)
                    with target.open('xb') as output:
                        output.write(chunk)
                    dump(index, dict(offset=start, bytes=amount, sha256=sha(target)))
                    # Keep the partial receipt artifact too; no cache cleanup.
                    self.event(dict(kind='completed', offset=start, actual_body_bytes=amount,
                                    sha256=sha(target), charged_bytes=0))
            except AcquisitionStop:
                raise
            except Exception:
                self.transport_uncertain = True
                raise AcquisitionStop('Storage transport failed; private partial cache retained; exception text omitted') from None
        self.position += len(chunk)
        self.buffer.extend(chunk)
        return True

    def read(self, size=-1):
        if size == 0:
            return b''
        if size is None or size < 0:
            raise AcquisitionStop('Unbounded archive reads are forbidden')
        while len(self.buffer) < size:
            if not self._fetch():
                break
        result = bytes(self.buffer[:size])
        del self.buffer[:size]
        return result

    def close(self):
        self.session.close()
        if self.probe is not None:
            self.probe.close()
        self.url = None
        self.key = None


class ScanLimit:
    def __init__(self, source, ceiling):
        self.source = source
        self.ceiling = ceiling
        self.bytes = 0

    def read(self, size=-1):
        if size == 0:
            return b''
        if size < 0:
            raise AcquisitionStop('Unbounded decompressed read forbidden')
        if self.bytes >= self.ceiling:
            raise AcquisitionStop('Decompressed scan cap reached')
        data = self.source.read(min(size, self.ceiling - self.bytes))
        self.bytes += len(data)
        return data


def metadata_snapshot(fileobj, config, destination, diagnostics=None, expected_size=None, eligible_paths=None):
    """Scan bounded source metadata completely; sample speakers, not a row prefix.

    This happens before split freeze, audio decoding and tokenizer fitting. The
    seed and quotas are fixed in the profile and never selected from test quality.
    """
    settings = config['prefix_inspection']
    source_cap = settings['metadata_source_bytes']
    row_cap = settings['metadata_source_rows']
    retained_cap = config['limits']['metadata_bytes']
    speaker_cap = config['limits']['speakers']
    clips_cap = config['limits']['clips_per_speaker']
    seed = str(config['seed'])
    stats = diagnostics if diagnostics is not None else {}
    stats.update(metadata_sampling='complete-bounded-train-tsv-seeded-speakers-v3',
                 metadata_source_complete=False, metadata_source_rows_scanned=0,
                 metadata_source_bytes_scanned=0, metadata_source_speakers_seen=0)
    if expected_size is not None and not 0 < expected_size <= source_cap:
        raise AcquisitionStop('Complete train.tsv exceeds the explicit 16MiB source-metadata cap; no partial-prefix fallback')
    consumed = 0
    digest = hashlib.sha256()
    def line():
        nonlocal consumed
        remaining = source_cap - consumed
        if remaining <= 0:
            # Exact-size sources can finish without a speculative extra read.
            if expected_size == consumed:
                return b''
            raise AcquisitionStop('Decoded source-metadata byte cap reached before complete train.tsv')
        value = fileobj.readline(remaining)
        consumed += len(value)
        digest.update(value)
        stats['metadata_source_bytes_scanned'] = consumed
        if value and not value.endswith(b'\n'):
            raise AcquisitionStop('Incomplete source TSV line; refusing a biased/truncated sample')
        return value
    header = line().decode('utf-8-sig').rstrip('\r\n').split('\t')
    if len(set(header)) != len(header) or not {'client_id', 'path', 'sentence', 'locale'}.issubset(header):
        raise AcquisitionStop('Official train.tsv lacks unique required fields')
    pools, all_speakers, all_sources = {}, set(), set()
    source_rows = 0
    while True:
        if source_rows >= row_cap:
            if expected_size == consumed:
                break
            raise AcquisitionStop('Source-metadata row cap reached; no first-row-prefix fallback')
        data = line()
        if not data:
            break
        # References can contain literal/unmatched quotes; they are TSV text,
        # not CSV quoting instructions that may swallow following tab fields.
        values = next(csv.reader([data.decode('utf-8').rstrip('\r\n')],
                                 delimiter='\t', quoting=csv.QUOTE_NONE))
        if len(values) != len(header):
            raise AcquisitionStop(f'TSV column count mismatch at data row {source_rows} (0-based): expected {len(header)}, got {len(values)}')
        row = dict(zip(header, values))
        name = safe_name(row['path'])
        client = row['client_id']
        if not client or client != client.strip() or row['locale'] != 'fa' or not row['sentence'].strip():
            raise AcquisitionStop('Invalid source identity/locale/reference; no invented replacements')
        speaker = hashed('cv-client:' + client)
        if name in all_sources:
            raise AcquisitionStop('Repeated source path in official train.tsv; review before selection')
        all_sources.add(name)
        all_speakers.add(speaker)
        index = source_rows
        source_rows += 1
        stats.update(metadata_source_rows_scanned=source_rows,
                     metadata_source_speakers_seen=len(all_speakers))
        # Cache recovery must filter availability BEFORE sampling speakers/clips.
        # Still validate/hash/count the complete source TSV above.
        if eligible_paths is not None and name not in eligible_paths:
            continue
        rank = (hashed(seed + ':metadata-speaker:' + speaker), speaker)
        if speaker not in pools:
            if len(pools) >= speaker_cap:
                worst = max(pools, key=lambda s: pools[s]['rank'])
                if rank >= pools[worst]['rank']:
                    continue
                # Only discard an in-memory provisional candidate; no persisted
                # run, cache or evidence is deleted or overwritten.
                del pools[worst]
            pools[speaker] = dict(rank=rank, records=[])
        records = pools[speaker]['records']
        records.append((hashed(seed + ':metadata-clip:' + name), name, index, row))
        records.sort(key=lambda entry: (entry[0], entry[1]))
        del records[clips_cap:]
    if expected_size is not None and consumed != expected_size:
        raise AcquisitionStop('Source train.tsv byte count differs from tar member size')
    stats.update(metadata_source_complete=True, metadata_source_sha256=digest.hexdigest())
    if eligible_paths is not None:
        stats['metadata_sampling'] = 'complete-bounded-train-tsv-cache-availability-before-seeded-speakers-v5'
    retained = [record for speaker in sorted(pools, key=lambda s: pools[s]['rank'])
                for record in pools[speaker]['records']]
    if not retained:
        raise AcquisitionStop('Complete source metadata contains no usable records after eligibility filtering')
    if len(retained) > config['limits']['metadata_rows']:
        raise AcquisitionStop('Retained metadata row cap exceeded; explicit profile review required')
    result, raw = [], []
    for rank, name, index, row in retained:
        raw.append(dict(row, source_tsv_row=index))
        result.append(dict(path=name, client_id=row['client_id'], sentence=row['sentence'],
            sentence_id=row.get('sentence_id'), source_tsv_row=index, locale=row['locale'], validated=True,
            validation_basis='official pinned release train.tsv; dataset datasheet lists training splits within validated clips',
            duration_metadata_seconds=None, bytes=None, original_sha256=None))
    encoded = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in result).encode()
    raw_encoded = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in raw).encode()
    if len(encoded) + len(raw_encoded) > retained_cap:
        raise AcquisitionStop('Combined retained metadata exceeds 8MiB; no automatic truncation/tuning')
    stats.update(metadata_retained_rows=len(result), metadata_retained_bytes=len(encoded) + len(raw_encoded),
                 metadata_retained_speakers=len(pools))
    with destination.open('xb') as stream:
        stream.write(encoded)
    with (destination.parent / 'source-rows.jsonl').open('xb') as stream:
        stream.write(raw_encoded)
    dump(destination.parent / 'metadata-sampling.json', stats)
    return result, consumed, header


def main():
    import gzip
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--ledgers', type=Path)
    args = parser.parse_args()
    if platform.system() != 'Linux' or not Path('/kaggle/working').is_dir():
        raise RuntimeError('Acquisition is Kaggle-only')
    config = read(args.run / 'private/config.json')
    if config != read(CONFIG):
        raise RuntimeError('Frozen profile differs from checkout; use the exact pushed SHA and a fresh run')
    actual = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != (args.run / 'project-commit.txt').read_text().strip():
        raise RuntimeError('Project SHA changed')
    for relative, expected in read(args.run / 'private/implementation-lock.json').items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError('Implementation changed after run initialization; preserve run and use exact pushed code')
    settings = config['prefix_inspection']
    if settings.get('cache_only_recovery'):
        raise RuntimeError('Network acquisition is disabled in this profile; use cache_subset.py with the existing cache')
    key = clean_key(os.environ.pop(config['api_probe']['environment_variable'], ''))
    evidence = read(CONFIG.parent / 'user-access-evidence-v1.json')
    destination = args.run / 'private/acquisition'
    destination.mkdir(exist_ok=False)
    clips = destination / 'clips'
    clips.mkdir()
    cache = Path(settings['cache_root'])
    cache.mkdir(parents=True, exist_ok=True)
    lockfile = (cache / 'acquisition.lock').open('a')
    fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def expired(signum, frame):
        raise AcquisitionStop('Acquisition wall-time cap reached')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(settings['wall_seconds'])
    reader = RangeReader(cache, settings, evidence, key, config['api_probe'])
    report = dict(gate_2='OPEN', scope='seeded speaker-balanced sample of complete bounded official train.tsv; not uniform across CV27',
                  audio_decoded=False, augmentation=False, training=False,
                  full_archive_checksum_verified=False, prior_transfer_history_complete=False)
    acquired, members = [], []
    selected = None
    try:
        root = config['source']['release'] + '/fa'
        # The gzip stream and the tar stream both stay sequential and bounded.
        with gzip.GzipFile(fileobj=reader, mode='rb') as zipped:
            limited = ScanLimit(zipped, settings['uncompressed_scan_cap_bytes'])
            with tarfile.open(fileobj=limited, mode='r|') as archive:
                for member in archive:
                    relative = PurePosixPath(member.name)
                    if relative.is_absolute() or '..' in relative.parts or member.issym() or member.islnk():
                        raise AcquisitionStop('Unsafe archive member; no filesystem extraction performed')
                    if len(members) < 1000:
                        members.append(dict(name=member.name, bytes=member.size))
                    if not member.isfile():
                        continue
                    if member.name == root + '/train.tsv' and selected is None:
                        metadata_file = destination / 'metadata.jsonl'
                        with archive.extractfile(member) as stream:
                            snapshot, retained, columns = metadata_snapshot(stream, config, metadata_file, diagnostics=report, expected_size=member.size)
                        report.update(metadata_rows=len(snapshot), metadata_speakers=len({r['client_id'] for r in snapshot}),
                                      metadata_tsv_bytes_parsed=retained, metadata_member_bytes=member.size,
                                      metadata_prefix_bytes_consumed=reader.position, columns=columns)
                        # All observed identities are private; no references/IDs in review.
                        dump(destination / 'exposure-ledger.json', dict(usage_class='source_access_metadata_only',
                             metadata=[dict(source_id=r['path'], speaker_hash=hashed('cv-client:' + r['client_id'].strip())) for r in snapshot]))
                        receipt = dict(dataset_id=config['source']['dataset_id'], release=config['source']['release'],
                            locale='fa', terms_accepted_at=None, access_verified_at=utc(),
                            access_basis='official_api_and_verified_range_cache',
                            official_subset_route='bounded official archive Range stream; selected clips pending',
                            route_evidence='private/acquisition/exposure-ledger.json and persistent Range cache ledger',
                            metadata_sha256=sha(metadata_file), subset_origin_checksum=sha(metadata_file),
                            checksum_scope='metadata_snapshot; full archive checksum not computed',
                            source_metadata_member=member.name,
                            source_metadata_sha256=report['metadata_source_sha256'],
                            source_metadata_rows=report['metadata_source_rows_scanned'],
                            metadata_sampling=report['metadata_sampling'],
                            source_archive_api_sha256=evidence['archive_sha256_reported_by_api'],
                            speaker_mapping_evidence=None, exposure_history_evidence=None,
                            reencoded_duplicate_review_evidence=None)
                        receipt_file = destination / 'access-receipt.json'
                        dump(receipt_file, receipt)
                        print(f'Metadata: کل train.tsv در سقف بررسی شد: {report["metadata_source_rows_scanned"]} ردیف و {report["metadata_source_speakers_seen"]} گوینده؛ pool ثابت نگهداری‌شده: {len(snapshot)} ردیف و {report["metadata_speakers"]} گوینده؛ اکنون split فریز می‌شود.', flush=True)
                        plan(argparse.Namespace(run=args.run, metadata=metadata_file, receipt=receipt_file, ledgers=args.ledgers))
                        selected = {r['source_id']: r for r in rows(args.run / 'private/selection.jsonl')}
                        reader.phase = 'audio'
                        continue
                    if selected and member.name.startswith(root + '/clips/'):
                        name = relative.name
                        if name not in selected:
                            continue
                        if member.name != root + '/clips/' + name or not 0 < member.size <= selected[name]['reserved_bytes']:
                            raise AcquisitionStop('Selected clip size/path differs from frozen budget')
                        target = clips / name
                        with archive.extractfile(member) as stream, target.open('xb') as output:
                            remaining = member.size
                            while remaining:
                                block = stream.read(min(65536, remaining))
                                if not block:
                                    raise AcquisitionStop('Truncated selected MP3')
                                output.write(block)
                                remaining -= len(block)
                        acquired.append(dict(source_id=name, bytes=member.size, sha256=sha(target)))
                        if len(acquired) == len(selected):
                            break
        if selected is None:
            raise AcquisitionStop('Official release/fa/train.tsv not found in bounded prefix; do not widen to full corpus')
        if len(acquired) != len(selected):
            raise AcquisitionStop('Some frozen selected clips were not reached within the bounded archive scan; no replacement or seed tuning')
        report['selected_audio_complete'] = True
    except Exception as error:
        report['selected_audio_complete'] = False
        report['error_type'] = type(error).__name__
        report['reason'] = str(error) if isinstance(error, (AcquisitionStop, ValueError)) else 'Execution failed; exception text omitted to protect credentials/URLs'
    finally:
        signal.alarm(0)
        report.update(archive_body_bytes_this_attempt=reader.network_bytes,
                      cached_body_bytes_reused=reader.cached_bytes,
                      persistent_charged_bytes=reader.charged(), storage_requests=reader.asset_requests,
                      api=reader.api_report, requests_version=reader.client_version,
                      received_transport_uncertain=reader.transport_uncertain,
                      selected_clips=len(selected) if selected is not None else None,
                      acquired_clips=len(acquired), cache_ledger_sha256=sha(reader.ledger))
        jsonl(destination / 'acquired-clips.jsonl', acquired)
        dump(destination / 'archive-members-inspected.json', members)
        dump(args.run / 'review/acquisition-summary.json', report)
        reader.close()
        fcntl.flock(lockfile, fcntl.LOCK_UN)
        lockfile.close()
    print(f'دریافت محدود: metadata={report.get("metadata_rows", 0)}، صوت محفوظ={len(acquired)}؛ شبکهٔ این تلاش={report["archive_body_bytes_this_attempt"]} بایت؛ gate باز است.', flush=True)
    if not report['selected_audio_complete']:
        print(f'توقف: {report["reason"]}؛ ردیف‌های منبع بررسی‌شده={report.get("metadata_source_rows_scanned", 0)}، گویندگان دیده‌شده={report.get("metadata_source_speakers_seen", 0)}.', flush=True)
        raise SystemExit(2)
    print('صوت‌های انتخاب ثابت دریافت شدند؛ سلول ۵ صحت decode و مدت را بررسی می‌کند. آموزش شروع نشده است.', flush=True)


if __name__ == '__main__':
    main()
