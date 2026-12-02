"""Build a fresh pinned worktree from cached Git objects, never reset old trees."""
import argparse
import subprocess
from pathlib import Path

from eval_common import budget, kaggle_only, read, write


def build(seed, destination, run):
    revision = read(run / 'pins.json')['icefall_revision']
    expected = run.parent.parent / 'source-trees' / run.name / 'icefall'
    if destination.resolve() != expected.resolve():
        raise ValueError('Fresh checkout must be in this run\'s independent source-trees directory')
    receipt = run / 'source-checkout.json'
    if destination.exists():
        if not receipt.is_file() or read(receipt)['icefall_directory'] != str(destination):
            raise RuntimeError('Partial/unregistered source tree preserved; use a fresh attempt, not reset/delete')
        actual = subprocess.check_output(['git', '-C', str(destination), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != revision:
            raise RuntimeError('Existing per-run checkout has a different revision')
        print(f'Reused per-run checkout; full source audit follows: {destination}')
        return
    # Check commit availability without inspecting or changing the seed worktree.
    subprocess.run(['git', '-C', str(seed), 'cat-file', '-e', revision + '^{commit}'], check=True)
    raw = subprocess.check_output(['git', '-C', str(seed), 'ls-tree', '-r', '-l', '-z', revision])
    source_bytes = 0
    for row in raw.split(b'\0'):
        if row:
            header = row.split(b'\t', 1)[0].split()
            if header[1] == b'blob':
                source_bytes += int(header[3])
    budget(run, source_bytes + 64 * 1024 * 1024)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # --shared borrows only the immutable object database. Modified worktree
    # files are never copied. Explicit checkout flags create actual Linux links
    # and executable bits rather than retaining restored placeholders.
    subprocess.run(['git', 'clone', '--shared', '--no-checkout', str(seed), str(destination)], check=True)
    subprocess.run(['git', '-C', str(destination), '-c', 'core.symlinks=true',
                    '-c', 'core.filemode=true', 'checkout', '--detach', revision], check=True)
    actual = subprocess.check_output(['git', '-C', str(destination), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != revision:
        raise RuntimeError('Fresh checkout revision mismatch')
    write(receipt, dict(icefall_directory=str(destination), seed_directory=str(seed),
          icefall_revision=revision, tracked_source_bytes=source_bytes,
          method='local shared Git objects + explicit fresh checkout; old worktree untouched',
          dataset_or_weight_downloaded=False))
    print(f'Fresh pinned source tree ready: {destination}; tracked bytes={source_bytes}; legacy tree preserved')


def main():
    kaggle_only()
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    build(args.seed, args.destination, args.run)


if __name__ == '__main__':
    main()
