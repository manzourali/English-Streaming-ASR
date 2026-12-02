"""Prepare uploaded LibriCSS using metadata before any model output.

Supports Kaggle-extracted for_release or one still-compressed for_release.zip.
Only selected recording WAVs are read/copied; never extract the complete ZIP.
All execution, including software tests/audio header inspection, is Kaggle-only.
"""
import argparse
import hashlib
import os
import re
import stat
import time
import zipfile
from pathlib import Path, PurePosixPath

from eval_common import ROOT, budget, config, kaggle_only, read, sha256, write
from selection import OFFICIAL, candidates, choose, transcript


def session_info(relative, cfg):
    """Accept only the exact official condition/session transcript layout."""
    parts = PurePosixPath(relative).parts
    if len(parts) != 5 or parts[0] != 'for_release' or parts[1] not in cfg['targets'] or parts[3:] != ('transcription', 'meeting_info.txt'):
        return None
    match = re.fullmatch(r'overlap_ratio_[\d.]+_sil[\d.]+_[\d.]+_session(\d+)_actual[\d.]+', parts[2])
    if not match or int(match[1]) not in cfg['test_sessions']:
        return None
    return dict(session=int(match[1]), condition=parts[1],
                recording_id=f'{parts[1]}_session{int(match[1])}',
                recording_dir='/'.join(parts[:3]))


def safe_member(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or '\\' in name:
        raise ValueError('Unsafe ZIP path; no extraction started')
    return path


def verify_prepared(run):
    binding = read(run / 'prepared-input.json')
    for name in ('prepared-provenance.json', 'preselection.json'):
        if sha256(run / name) != binding['sha256'][name]:
            raise RuntimeError('Prepared input metadata changed; preserve evidence')
    if not (Path(binding['path']) / 'for_release').is_dir():
        raise RuntimeError('Prepared source no longer mounted; reconnect the same input/cache')
    return binding


def mounted_path(mount):
    mount = mount.resolve(strict=True)
    if not mount.is_relative_to(Path('/kaggle/input')):
        raise ValueError('Source must be a read-only Kaggle input')
    return mount


def prepare(run, mount):
    import soundfile as sf
    cfg = config(run)
    settings = read(run / 'data-input-settings.json')
    mount = mounted_path(mount)
    if (run / 'prepared-input.json').exists():
        binding = verify_prepared(run)
        if binding['mount'] != str(mount):
            raise RuntimeError('Input mount changed; use a fresh attempt')
        print(f'Reused immutable prepared source: {binding["path"]}; {run / "preselection.json"}')
        return
    write(run / 'data-preparation-started.json', dict(mount=str(mount), network_bytes=0))
    started = time.monotonic()
    def deadline():
        if time.monotonic() - started > settings['preparation_seconds']:
            raise TimeoutError('Data preparation deadline exceeded; partial evidence retained')
    for name, digest in read(run / 'code-hashes.json').items():
        if sha256(ROOT / name) != digest:
            raise RuntimeError('Source/config changed since run initialization')
    roots = [p for p in mount.rglob('for_release') if p.is_dir()]
    roots = [p for p in roots if any(p.glob('*/overlap_ratio_*/transcription/meeting_info.txt'))]
    if len(roots) > 1:
        raise ValueError('Multiple extracted for_release roots in this dataset')
    archive = None
    lookup = {}
    metadata = run / 'source-metadata'
    metadata.mkdir()
    total_metadata = 0
    source_files = {}
    try:
        if roots:
            source = roots[0].parent
            mode = 'mounted_extracted_corpus; no raw copy'
            for path in sorted(roots[0].glob('*/overlap_ratio_*/transcription/meeting_info.txt')):
                relative = path.relative_to(source).as_posix()
                if session_info(relative, cfg) is not None:
                    total_metadata += path.stat().st_size
                    if total_metadata > cfg['limits']['metadata_bytes']:
                        raise RuntimeError('Reference metadata cap exceeded')
                    source_files[relative] = path
        else:
            zips = sorted(mount.rglob('for_release.zip'))
            if len(zips) != 1:
                raise ValueError('Need one extracted for_release directory or one for_release.zip under the supplied mount')
            archive = zipfile.ZipFile(zips[0])
            members = archive.infolist()
            if len(members) > settings['max_zip_members']:
                raise RuntimeError('ZIP member count exceeds configured cap')
            for item in members:
                path = safe_member(item.filename)
                if stat.S_ISLNK(item.external_attr >> 16):
                    raise ValueError('ZIP symlinks are not accepted')
                if 'for_release' not in path.parts or item.is_dir():
                    continue
                relative = PurePosixPath(*path.parts[path.parts.index('for_release'):]).as_posix()
                if relative in lookup:
                    raise ValueError('Duplicate ZIP member after root normalization')
                lookup[relative] = item
            source = run.parent.parent / 'data-cache' / run.name
            if source.exists():
                raise FileExistsError('Keep partial data-cache; use a fresh attempt')
            source.mkdir(parents=True)
            mode = 'mounted_zip; bounded selected-recording extraction only'
            for relative, item in sorted(lookup.items()):
                if session_info(relative, cfg) is None:
                    continue
                total_metadata += item.file_size
                if total_metadata > cfg['limits']['metadata_bytes']:
                    raise RuntimeError('Reference metadata cap exceeded')
                deadline()
                path = metadata / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as src, path.open('xb') as dst:
                    remaining = item.file_size
                    while remaining:
                        block = src.read(min(1024 * 1024, remaining))
                        if not block:
                            raise ValueError('Truncated ZIP transcript')
                        dst.write(block)
                        remaining -= len(block)
                source_files[relative] = path
        if not source_files:
            raise ValueError('No valid session1–9 LibriCSS transcripts found')
        pool = []
        recordings = {}
        for relative, path in sorted(source_files.items()):
            deadline()
            info = session_info(relative, cfg)
            if info['recording_id'] in recordings:
                raise ValueError('Duplicate condition/session recording')
            recordings[info['recording_id']] = dict(info, transcript_relative=relative)
            pool.extend(dict(**info, **candidate) for candidate in candidates(transcript(path), cfg, info['condition']))
        candidate_count = len(pool)
        rows, rejected = choose(pool, cfg)
        if not rows:
            raise ValueError('No complete two-speaker 10–60s samples; conditions not relaxed')
        selected_ids = sorted({row['recording_id'] for row in rows})
        required = []
        for key in selected_ids:
            info = recordings[key]
            required += [info['transcript_relative'], info['recording_dir'] + '/record/raw_recording.wav']
        sizes = {}
        for relative in required:
            sizes[relative] = lookup[relative].file_size if archive else (source / relative).stat().st_size
        total_bytes = sum(sizes.values())
        if total_bytes > cfg['limits']['source_bytes']:
            raise RuntimeError('Planned source recording bytes exceed source cap; do not silently reduce samples')
        # Reserve selected audio/report/archive headroom before ZIP extraction.
        headroom = int(sum(r['duration'] for r in rows) * 16000 * 4 * 4) + 32 * 1024 * 1024
        budget(run, (total_bytes if archive else 0) + headroom)
        write(run / 'preparation-plan.json', dict(source_mode=mode, mount=str(mount),
              test_transcripts=len(source_files), metadata_bytes=total_metadata,
              candidate_samples=candidate_count, planned_samples=len(rows),
              selected_recordings=len(selected_ids), selected_source_bytes=total_bytes,
              selected_source_copy_bytes=total_bytes if archive else 0,
              scope='metadata selection from already uploaded corpus; not subset download',
              required_files=required, network_bytes=0, rejected=rejected))
        files = {}
        for relative in required:
            deadline()
            target = source / relative
            if archive:
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + '.partial')
                with archive.open(lookup[relative]) as src, partial.open('xb') as dst:
                    remaining = sizes[relative]
                    while remaining:
                        deadline()
                        block = src.read(min(1024 * 1024, remaining))
                        if not block:
                            raise ValueError('Truncated selected ZIP member')
                        dst.write(block)
                        remaining -= len(block)
                os.link(partial, target)
                partial.unlink()
            if not target.resolve(strict=True).is_relative_to(source.resolve()):
                raise ValueError('Source file escapes mounted/prepared corpus root')
            files[relative] = dict(bytes=target.stat().st_size, sha256=sha256(target))
            if relative.endswith('.wav'):
                header = sf.info(target)
                if header.samplerate != 16000 or header.channels != 7:
                    raise ValueError('SDM source must be actual 16kHz 7-channel raw recording')
                files[relative].update(sample_rate=header.samplerate, channels=header.channels)
        write(run / 'preselection.json', dict(config_sha256=sha256(run / 'config.json'),
              samples=[dict(recording_id=r['recording_id'], offset=r['offset'], duration=r['duration']) for r in rows]))
        write(run / 'prepared-provenance.json', dict(official_drive_file_id=OFFICIAL,
              audio_type='SDM', complete_transcripts=True, terms_reviewed=None, private_use_only=True,
              acquisition_description='User supplied official LibriCSS for_release archive as Kaggle input; selected files verified by SHA256; origin independently unverified',
              declared_source=settings['declared_source'], source_authenticity='user-declared; not cryptographically authenticated against official corpus checksum',
              publication_policy=settings['publication'], recording_allowlist=[recordings[k]['recording_dir'] for k in selected_ids], files=files))
        write(run / 'prepared-input.json', dict(path=str(source), mount=str(mount), mode=mode,
              provenance_file=str(run / 'prepared-provenance.json'), plan_file=str(run / 'preselection.json'),
              sha256={name: sha256(run / name) for name in ('prepared-provenance.json', 'preselection.json')},
              network_bytes=0, source_recordings=len(selected_ids), planned_samples=len(rows)))
        print(f'Prepared uploaded LibriCSS: {len(source_files)} test transcripts inspected; {len(rows)}/28 planned samples; {len(selected_ids)} selected recordings; {total_bytes} source bytes; 0 network bytes')
        print(f'Mode: {mode}; source: {source}; metadata: {run / "prepared-input.json"}')
    finally:
        if archive:
            archive.close()


def main():
    kaggle_only()
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--input', type=Path)
    args = parser.parse_args()
    mount = args.input or Path(read(args.run / 'data-input-settings.json')['mount'])
    try:
        prepare(args.run, mount)
    except Exception as error:
        write(args.run / f'data-preparation-failure-{time.time_ns()}.json', dict(error_type=type(error).__name__, reason=str(error)))
        raise


if __name__ == '__main__':
    main()
