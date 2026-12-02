"""Audit executable source separately from bounded, non-executable run reports."""
import argparse
import stat
import subprocess
import time
from pathlib import Path

from eval_common import kaggle_only, read, sha256, write
from git_content import GitContent

SAMPLER = 'egs/libricss/SURT/dprnn_zipformer/asr_datamodule.py'
REPORT_SUFFIXES = {'.log', '.json', '.csv', '.txt'}
REPORT_BYTE_CAP = 16 * 1024 * 1024


def git_paths(root, *args):
    raw = subprocess.check_output(['git', '-C', str(root), *args, '-z'])
    return sorted(p.decode('utf-8') for p in raw.split(b'\0') if p)


def collect(root, pins, base):
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    changed = git_paths(root, 'diff', 'HEAD', '--name-only')
    untracked = git_paths(root, 'ls-files', '--others', '--exclude-standard')
    verified, unexpected = [], []
    tree = GitContent(root, {SAMPLER: base['patched_source_sha256']['asr_datamodule.py']})
    try:
        for relative in changed:
            try:
                category = tree.classify(relative)
                if relative == SAMPLER:
                    category = 'authorized_sampler_patch'
                actual_mode = (root / relative).lstat().st_mode
                kind = '120000' if stat.S_ISLNK(actual_mode) else (
                    '040000' if stat.S_ISDIR(actual_mode) else ('100755' if actual_mode & 0o111 else '100644'))
                verified.append(dict(path=relative, category=category,
                                     head_mode=tree.entries[relative][0], worktree_mode=kind))
            except (ValueError, OSError) as error:
                unexpected.append(dict(path=relative, reason=str(error)))
        verified_materialized = set(tree.verified_materialized_files)
    finally:
        tree.close()
    artifacts, blocked = [], []
    total = 0
    for relative in untracked:
        if relative in verified_materialized:
            continue  # exact pinned bytes underneath a materialized directory link
        path = root / relative
        # Never allow untracked Python, native modules, import hooks, symlinks or
        # archives. Logs/JSON/CSV/text are not inputs to this frozen model loader.
        if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve())
                or path.suffix not in REPORT_SUFFIXES
                or total + path.stat().st_size > REPORT_BYTE_CAP):
            blocked.append(relative)
            continue
        size = path.stat().st_size
        total += size
        artifacts.append(dict(path=relative, bytes=size, sha256=sha256(path)))
    mismatches = []
    for relative, expected in pins['source_sha256'].items():
        if relative == SAMPLER:
            expected = base['patched_source_sha256']['asr_datamodule.py']
        path = root / relative
        actual = sha256(path) if path.is_file() else None
        if actual != expected:
            mismatches.append(dict(path=relative, expected_sha256=expected, actual_sha256=actual))
    problems = []
    if revision != pins['icefall_revision']:
        problems.append('Icefall revision differs from pin')
    if SAMPLER not in changed or unexpected:
        problems.append('Tracked source content differs from sampler-only patch contract')
    if blocked:
        problems.append('Untracked executable/unknown/oversized paths are not permitted')
    if mismatches:
        problems.append('Pinned recipe source bytes differ')
    return dict(status='passed' if not problems else 'blocked', revision=revision,
                expected_revision=pins['icefall_revision'], changed_tracked_paths=changed,
                expected_changed_paths=[SAMPLER], blocked_untracked_paths=blocked,
                content_verified_tracked_paths=verified, unexpected_tracked_paths=unexpected,
                verified_materialized_file_count=len(verified_materialized),
                permitted_non_executable_reports=artifacts, source_hash_mismatches=mismatches,
                problems=problems, policy='pinned Git source bytes plus exact sampler patch; permissions and materialized links accepted only after effective-content verification; no reset/config edits')


def check(root, run):
    report = collect(root, read(run / 'pins.json'), read(run / 'base-pins.json'))
    path = run / f'icefall-worktree-audit-{time.time_ns()}.json'
    write(path, report)
    if report['status'] != 'passed':
        details = []
        if report['revision'] != report['expected_revision']:
            details.append(f'revision={report["revision"]}')
        if SAMPLER not in report['changed_tracked_paths']:
            details.append('required sampler patch absent from Git diff')
        if report['unexpected_tracked_paths']:
            details.append(f'unexpected tracked content ({len(report["unexpected_tracked_paths"])}): {report["unexpected_tracked_paths"][:8]}')
        if report['blocked_untracked_paths']:
            details.append(f'blocked untracked ({len(report["blocked_untracked_paths"])}): {report["blocked_untracked_paths"][:8]}')
        if report['source_hash_mismatches']:
            details.append(f'hash mismatches={[r["path"] for r in report["source_hash_mismatches"]]}')
        raise RuntimeError('Icefall source audit blocked: ' + '; '.join(details) + f'. Full report: {path}. No files were deleted or reset.')
    print(f'Icefall source verified by pinned content; {len(report["content_verified_tracked_paths"])} changed representations checked; '
          f'{len(report["permitted_non_executable_reports"])} non-executable reports recorded; {path}')
    return report


def main():
    kaggle_only()
    parser = argparse.ArgumentParser()
    parser.add_argument('icefall', type=Path)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    check(args.icefall, args.run)


if __name__ == '__main__':
    main()
