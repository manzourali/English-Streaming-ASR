"""Discover existing official private inputs; no download or mutation of old caches."""
import argparse
import time
from pathlib import Path

from eval_common import kaggle_only, read, sha256, write
from selection import OFFICIAL


def record_blocker(path, value):
    """Keep the first blocker and append each retry without replacing evidence."""
    if not path.exists():
        write(path, value)
    event = path.with_name(f'{path.stem}-attempt-{time.time_ns()}.json')
    write(event, value)
    return event


def record_input(path, value):
    """A repeated successful discovery can reuse the exact same input binding."""
    if path.exists():
        if read(path) != value:
            raise SystemExit(f'Input binding changed: {path}. Preserve this run and start a fresh Run ID.')
    else:
        write(path, value)


def discover_data(input_root):
    """Inspect names/metadata only; never decode audio or manufacture provenance."""
    matches, checks = [], []
    raw_files = sorted(input_root.rglob('raw_recording.wav'))
    transcripts = sorted(input_root.rglob('meeting_info.txt'))
    for path in sorted(input_root.rglob('provenance.json')):
        reason = None
        if path.stat().st_size > 16777216:
            reason = 'provenance_too_large'
        else:
            try:
                prov = read(path)
                if not isinstance(prov, dict):
                    reason = 'provenance_not_object'
                elif prov.get('official_drive_file_id') != OFFICIAL:
                    reason = 'different_or_missing_official_source_id'
                elif not (path.parent / 'for_release').is_dir():
                    reason = 'missing_adjacent_for_release_directory'
                else:
                    matches.append(path.parent)
            except (ValueError, OSError):
                reason = 'unreadable_or_invalid_json'
        checks.append(dict(path=str(path), status=reason or 'eligible_root'))
    if len(matches) > 1:
        category = 'MULTIPLE_LIBRICSS_INPUTS'
        action = 'Keep exactly one intended LibriCSS source attached; eligible roots are listed in the report.'
    elif len(matches) == 1:
        category, action = 'FOUND', 'Validate source inventory before inference.'
    elif not raw_files:
        category = 'LIBRICSS_AUDIO_NOT_FOUND'
        action = 'Attach the actual extracted official LibriCSS recordings and complete meeting_info transcripts. Model files and Persian phase-2 data cannot replace them.'
    elif not checks:
        category = 'LIBRICSS_PROVENANCE_MISSING'
        action = 'Audio filenames exist, but provenance.json is missing. Supply actual source provenance using the input contract; do not invent declarations.'
    else:
        category = 'LIBRICSS_LAYOUT_OR_PROVENANCE_INVALID'
        action = 'Correct the specific layout/provenance problems listed in the report; do not download another model.'
    return matches, dict(category=category, action=action, searched_root=str(input_root),
          eligible_roots=[str(p) for p in matches], provenance_checks=checks,
          raw_recording_files=len(raw_files), meeting_info_files=len(transcripts),
          raw_recording_parent_directories=sorted({str(p.parent) for p in raw_files}),
          audio_decoded=False, network_bytes=0)


def main():
    kaggle_only()
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['assets', 'data'])
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    if args.kind == 'assets':
        candidates = [Path('/kaggle/working/surt-base-1a/assets/model'),
                      Path('/kaggle/working/surt-libricss-eval/cache/model')]
        candidates += [p.parents[2] for p in Path('/kaggle/input').rglob('pretrained.pt')
                       if p.parent.name == 'surt_base' and p.parent.parent.name == 'exp']
        matches, checks = [], []
        for root in sorted(set(candidates)):
            problems = []
            for rel, digest in read(args.run / 'base-pins.json')['assets'].items():
                path = root / rel
                if not path.is_file():
                    problems.append(dict(file=rel, status='missing'))
                elif sha256(path) != digest:
                    problems.append(dict(file=rel, status='sha256_mismatch'))
            checks.append(dict(root=str(root), problems=problems))
            if not problems:
                matches.append(root)
        if not matches:
            event = record_blocker(args.run / 'asset-blocker.json', dict(status='BLOCKED_OFFICIAL_BASE_ASSETS',
                  checked_candidates=checks,
                  reason='Run cell 3b or mount/recover exp/surt_base/pretrained.pt and data/lang_bpe_500/{bpe.model,tokens.txt} with 1A hashes. Mini Persian checkpoint is ineligible. Discovery itself never downloads.'))
            raise SystemExit(f'BLOCKED: official English Base weights/tokenizer missing or hash-mismatched. '
                             f'Run cell 3b or mount/recover the three 1A assets; discovery did not download. '
                             f'Candidate details: {event}. Previous blocker preserved.')
        record_input(args.run / 'assets.json', dict(path=str(matches[0]), matching_directories=len(matches),
                                           model_type='official base; not adapted', fresh_network_bytes=0))
        print(f'Official Base/tokenizer hashes verified from existing cache: {matches[0]} (0 network bytes)')
    else:
        if (args.run / 'prepared-input.json').exists():
            from prepare_data import verify_prepared
            prepared = verify_prepared(args.run)
            record_input(args.run / 'data-input.json', dict(path=prepared['path'],
                  provenance_file=prepared['provenance_file'], plan_file=prepared['plan_file'],
                  fresh_network_bytes=0))
            print(f'Uploaded LibriCSS prepared input verified: {prepared["path"]}; '
                  f'{prepared["planned_samples"]}/28 planned samples; 0 dataset network bytes')
            return
        matches, diagnostic = discover_data(Path('/kaggle/input'))
        if len(matches) != 1:
            event = record_blocker(args.run / 'data-blocker.json', dict(status='BLOCKED_PRIVATE_INPUT',
                  diagnostic=diagnostic,
                  eligible_private_roots=len(matches), required_roots=1,
                  archive_bytes_observed=6407297637, full_extraction_bytes=None,
                  subset_download_verified=False, fresh_network_bytes=0,
                  reason='Need exactly one private extracted official source with provenance.json. No complete ZIP downloader or substitute corpus is authorized.'))
            print(f'Data check: {diagnostic["category"]}; raw recordings={diagnostic["raw_recording_files"]}, '
                  f'transcripts={diagnostic["meeting_info_files"]}, eligible roots={len(matches)}')
            print(diagnostic['action'])
            if diagnostic['eligible_roots']:
                print('Eligible roots: ' + ', '.join(diagnostic['eligible_roots']))
            raise SystemExit(f'BLOCKED_DATA: {diagnostic["category"]}. Details: {event}. '
                             'Model assets are a separate prerequisite; no dataset was downloaded.')
        record_input(args.run / 'data-input.json', dict(path=str(matches[0]), fresh_network_bytes=0))
        print(f'Private extracted official input located: {matches[0]}; metadata/hash validation runs before selection')


if __name__ == '__main__':
    main()
