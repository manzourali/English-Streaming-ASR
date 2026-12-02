"""Metadata-only selection from a privately mounted, extracted official subset.

No network client, archive downloader or data substitution is implemented.
All available meeting_info rows participate, including interfering utterances.
"""
import argparse
import hashlib
import re
import time
from collections import Counter
from pathlib import Path

from eval_common import ROOT, budget, config, kaggle_only, normalized, read, sha256, write

OFFICIAL = '1Piioxd5G_85K9Bhcr8ebdhXx0CnaHy7l'


def transcript(path):
    segments = []
    with path.open() as stream:
        next(stream)
        for index, line in enumerate(stream):
            start, end, speaker, utt, text = line.rstrip('\n').split('\t', 4)
            start, end = float(start), float(end)
            if not (0 <= start < end) or not normalized(text):
                raise ValueError(f'Invalid reference row {index}')
            segments.append(dict(start=start, end=end, speaker=speaker,
                                 utterance_id=utt, raw_text=text,
                                 normalized_text=normalized(text)))
    if not segments or len({s['utterance_id'] for s in segments}) != len(segments):
        raise ValueError('Empty/duplicate reference utterance IDs')
    return sorted(segments, key=lambda s: (s['start'], s['end'], s['utterance_id']))


def overlap(segments, duration):
    """Union time with >=2 DISTINCT active speakers / crop wall duration.

    Also report speech-union denominator; same-speaker overlaps do not count twice.
    """
    events = []
    for seg in segments:
        events.extend([(seg['start'], seg['speaker'], 1), (seg['end'], seg['speaker'], -1)])
    active, speech, simultaneous, peak, last = Counter(), 0.0, 0.0, 0, events[0][0]
    for timestamp in sorted({e[0] for e in events}):
        n = sum(v > 0 for v in active.values())
        delta = timestamp - last
        speech += delta * (n > 0)
        simultaneous += delta * (n >= 2)
        peak = max(peak, n)
        for _, speaker, change in (e for e in events if e[0] == timestamp):
            active[speaker] += change
        last = timestamp
    return dict(overlap_seconds=simultaneous, speech_union_seconds=speech,
                overlap_over_crop=simultaneous / duration,
                overlap_over_speech=simultaneous / speech if speech else None,
                max_simultaneous_speakers=peak)


def candidates(segments, cfg, condition):
    # Connected components prevent cuts through any active utterance. Combining
    # adjacent components permits natural gaps, but never drops an intervening row.
    clusters = []
    for s in segments:
        if not clusters or s['start'] >= clusters[-1]['end']:
            clusters.append(dict(start=s['start'], end=s['end'], segments=[s]))
        else:
            clusters[-1]['end'] = max(clusters[-1]['end'], s['end'])
            clusters[-1]['segments'].append(s)
    for i, first in enumerate(clusters):
        selected = []
        for last in clusters[i:]:
            duration = last['end'] - first['start']
            if duration > cfg['max_duration']:
                break
            selected.extend(last['segments'])
            speakers = {s['speaker'] for s in selected}
            if len(speakers) > cfg['distinct_speakers']:
                break
            if duration < cfg['min_duration'] or len(speakers) != cfg['distinct_speakers']:
                continue
            metrics = overlap(selected, duration)
            if (condition.startswith('OV') and metrics['overlap_seconds'] <= 0
                    or not condition.startswith('OV') and metrics['overlap_seconds'] > 1e-6):
                continue
            yield dict(offset=first['start'], duration=duration,
                       segments=list(selected), speakers=sorted(speakers), **metrics)


def choose(pool, cfg):
    """Seeded selection; prioritize session diversity, reject time/text reuse."""
    chosen, counts, session_counts = [], Counter(), Counter()
    rejected = Counter()
    def rank(row):
        key = f"{cfg['seed']}:{row['recording_id']}:{row['offset']:.6f}:{row['duration']:.6f}"
        return hashlib.sha256(key.encode()).hexdigest()
    for row in pool:
        row['selection_rank'] = rank(row)
    while True:
        eligible = [r for r in pool if counts[r['condition']] < cfg['targets'][r['condition']]]
        if not eligible:
            break
        row = min(eligible, key=lambda r: (session_counts[r['session']], r['selection_rank']))
        pool.remove(row)
        # Per-utterance text reuse is conservative, not a post-decode quality filter.
        texts = {s['normalized_text'] for s in row['segments']}
        ids = {s['utterance_id'] for s in row['segments']}
        duplicate = False
        for previous in chosen:
            if previous['recording_id'] == row['recording_id'] and max(previous['offset'], row['offset']) < min(previous['offset'] + previous['duration'], row['offset'] + row['duration']):
                rejected['temporal_overlap'] += 1
                duplicate = True
                break
            if ids & {s['utterance_id'] for s in previous['segments']} or texts & {s['normalized_text'] for s in previous['segments']}:
                rejected['repeated_utterance_id_or_text'] += 1
                duplicate = True
                break
        if not duplicate:
            chosen.append(row)
            counts[row['condition']] += 1
            session_counts[row['session']] += 1
    return chosen, dict(rejected)


def prepare(run, source, provenance=None, plan=None):
    cfg = config(run)
    limits = cfg['limits']
    if limits['network_bytes'] != 0 or limits['download_seconds'] != 0:
        raise ValueError('This phase supports only zero-network private data input')
    source = source.resolve(strict=True)
    for name, digest in read(run / 'code-hashes.json').items():
        if sha256(ROOT / name) != digest:
            raise RuntimeError(f'Selection code changed: {name}')
    provenance_file = provenance or source / 'provenance.json'
    if not provenance_file.is_file():
        write(run / 'data-blocker.json', dict(status='BLOCKED_DATA',
              reason='Need extracted official SDM subset and provenance.json; full ZIP download disabled',
              official_drive_file_id=OFFICIAL, archive_bytes_observed=6407297637,
              extracted_full_bytes=None, subset_download_verified=False))
        raise ValueError('Missing provenance.json; see data-blocker.json and input contract')
    if provenance_file.stat().st_size > limits['metadata_bytes']:
        raise ValueError('Provenance exceeds metadata cap')
    prov = read(provenance_file)
    if (prov['official_drive_file_id'] != OFFICIAL or prov['audio_type'] != 'SDM'
            or prov['complete_transcripts'] is not True
            or prov['private_use_only'] is not True or not prov['acquisition_description']):
        raise ValueError('Input provenance/terms/complete transcript contract not satisfied')
    if re.search(r'https?://|cookie|token|password', prov['acquisition_description'], re.I):
        raise ValueError('Provenance description must not contain URLs or credentials')
    corpus = source / 'for_release'
    paths = sorted(corpus.glob('*/overlap_ratio_*/transcription/meeting_info.txt'))
    if not paths:
        raise ValueError('No official extracted meeting_info files')
    pool, inventory, total, metadata_bytes = [], [], 0, provenance_file.stat().st_size
    begin = time.monotonic()
    for path in paths:
        # A mounted full corpus may have a metadata-selected recording allowlist.
        # Unselected raw WAVs are never hashed, copied or used for inference.
        if prov.get('recording_allowlist') is not None and path.parent.parent.relative_to(source).as_posix() not in prov['recording_allowlist']:
            continue
        recording = path.parent.parent
        condition = recording.parent.name
        if condition not in cfg['targets']:
            raise ValueError('Unrecognized official condition')
        match = re.fullmatch(r'overlap_ratio_[\d.]+_sil[\d.]+_[\d.]+_session(\d+)_actual[\d.]+', recording.name)
        if not match:
            raise ValueError('Unrecognized official session name')
        session = int(match[1])
        if session not in cfg['test_sessions']:
            continue
        wav = recording / 'record/raw_recording.wav'
        metadata_bytes += path.stat().st_size
        if metadata_bytes > limits['metadata_bytes']:
            raise ValueError('Transcript metadata cap reached')
        for p in (path, wav):
            if not p.resolve(strict=True).is_relative_to(source):
                raise ValueError('Input path escapes private source root')
            rel = p.relative_to(source).as_posix()
            expected = prov['files'][rel]
            if not re.fullmatch('[0-9a-f]{64}', expected['sha256']) or expected['bytes'] < 0:
                raise ValueError('Malformed provenance checksum/size')
            total += p.stat().st_size
            if total > limits['source_bytes'] or time.monotonic() - begin > limits['source_scan_seconds']:
                raise RuntimeError('Source inventory byte/time cap reached')
            if p.stat().st_size != expected['bytes'] or sha256(p) != expected['sha256']:
                raise ValueError('Source bytes/hash mismatch')
        file_meta = prov['files'][wav.relative_to(source).as_posix()]
        if file_meta['sample_rate'] != cfg['sample_rate'] or file_meta['channels'] != cfg['source_channels']:
            raise ValueError('Expected genuine 16kHz 7-channel raw SDM recording')
        segs = transcript(path)
        info = dict(session=session, recording_id=f'{condition}_session{session}',
                    condition=condition, source_file=str(wav), channel=cfg['channel'],
                    source_sha256=file_meta['sha256'], source_bytes=file_meta['bytes'],
                    source_sample_rate=file_meta['sample_rate'], source_channels=file_meta['channels'],
                    transcript_file=str(path), transcript_sha256=sha256(path))
        inventory.append(dict(**info, reference_utterances=len(segs)))
        pool.extend(dict(**info, **candidate) for candidate in candidates(segs, cfg, condition))
    counts = dict(Counter(r['condition'] for r in pool))
    rows, rejected = choose(pool, cfg)
    if plan is not None:
        expected = read(plan)
        actual = [dict(recording_id=r['recording_id'], offset=r['offset'], duration=r['duration']) for r in rows]
        if actual != expected['samples'] or expected['config_sha256'] != sha256(run / 'config.json'):
            raise RuntimeError('Selection differs from the pre-audio metadata plan; no replacement permitted')
    if len(rows) > limits['max_samples'] or sum(r['duration'] for r in rows) > limits['max_audio_seconds']:
        raise ValueError('Selected sample/audio cap exceeded')
    for i, row in enumerate(rows):
        row.update(sample_id=f'sample-{i:03d}', sample_rate=cfg['sample_rate'], channels=1,
                   seed=cfg['seed'], reason='Seeded metadata selection; two distinct speakers; complete utterances; no temporal/text reuse')
        row['config_sha256'] = sha256(run / 'config.json')
        row['segments'] = [dict(s, start=s['start'] - row['offset'], end=s['end'] - row['offset']) for s in row['segments']]
    session_count = len({r['session'] for r in rows})
    shortfalls = {k: n - sum(r['condition'] == k for r in rows) for k, n in cfg['targets'].items()}
    budget(run, 4 * limits['metadata_bytes'])
    write(run / 'inventory.json', dict(sources=inventory, source_bytes_verified=total,
          provenance_sha256=sha256(provenance_file), metadata_bytes=metadata_bytes))
    write(run / 'input-provenance.json', {key: prov[key] for key in (
          'official_drive_file_id', 'audio_type', 'complete_transcripts', 'terms_reviewed',
          'private_use_only', 'acquisition_description')})
    write(run / 'manifest.json', dict(samples=rows, segmentation=cfg['segmentation']))
    write(run / 'selection-report.json', dict(status='FROZEN' if rows else 'BLOCKED_NO_ELIGIBLE_SAMPLES',
          candidate_counts=counts, selected_counts=dict(Counter(r['condition'] for r in rows)),
          shortfalls=shortfalls, shortfall_reason='Only available complete two-speaker intervals, after time/text deduplication; no quality-based replacement',
          sessions=session_count, minimum_sessions_met=session_count >= cfg['min_sessions'],
          limited_session_coverage=session_count < cfg['min_sessions'], rejected=rejected,
          temporal_overlap_selected_pairs=0, repeated_reference_utterances=0,
          selection_before_inference=True, network_bytes=0))
    names = ['manifest.json', 'config.json', 'pins.json', 'base-pins.json', 'inventory.json', 'selection-report.json', 'input-provenance.json', 'code-hashes.json']
    if (run / 'prepared-input.json').exists():
        names += ['prepared-input.json', 'prepared-provenance.json', 'preselection.json']
    write(run / 'selection-seal.json', dict(files={n: sha256(run / n) for n in names}))
    print(f'Frozen {len(rows)}/28 samples, {session_count} sessions; shortfalls={shortfalls}; {run / "manifest.json"}')


def main():
    kaggle_only()
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('--provenance', type=Path)
    parser.add_argument('--plan', type=Path)
    args = parser.parse_args()
    prepare(args.run, args.source, args.provenance, args.plan)


if __name__ == '__main__':
    main()
