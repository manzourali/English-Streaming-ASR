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
        matches = []
        for p in Path('/kaggle/input').rglob('provenance.json'):
            if p.stat().st_size <= 16777216:
                try:
                    prov = read(p)
                    if prov.get('official_drive_file_id') == OFFICIAL and (p.parent / 'for_release').is_dir():
                        matches.append(p.parent)
                except (ValueError, KeyError):
                    continue
        if len(matches) != 1:
            event = record_blocker(args.run / 'data-blocker.json', dict(status='BLOCKED_PRIVATE_INPUT',
                  eligible_private_roots=len(matches), required_roots=1,
                  archive_bytes_observed=6407297637, full_extraction_bytes=None,
                  subset_download_verified=False, fresh_network_bytes=0,
                  reason='Need exactly one private extracted official source with provenance.json. No complete ZIP downloader or substitute corpus is authorized.'))
            raise SystemExit(f'BLOCKED: private source absent or ambiguous; see {event} and input contract. Previous blocker preserved.')
        record_input(args.run / 'data-input.json', dict(path=str(matches[0]), fresh_network_bytes=0))
        print(f'Private extracted official input located: {matches[0]}; metadata/hash validation runs before selection')


if __name__ == '__main__':
    main()
