"""Shared, dependency-free policy. Importing this module never loads audio/model."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from surt_base.common import sha256, normalize, errors, score as base_pi_score


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    """Immutable stage artifacts; interrupted writes never look complete."""
    path = Path(path)
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.exists():
        raise FileExistsError(f'Immutable artifact already exists: {path}; previous evidence was preserved')
    with tempfile.NamedTemporaryFile(mode='w', prefix=path.name + '.partial-', dir=path.parent, delete=False) as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    # link() fails if the final name exists; unlike rename it never overwrites.
    try:
        os.link(temporary, path)
    except FileExistsError:
        # Remove only this call's unpublished temporary, never prior artifacts.
        temporary.unlink()
        raise FileExistsError(f'Immutable artifact already exists: {path}; previous evidence was preserved') from None
    temporary.unlink()


def kaggle_only():
    if not Path('/kaggle/working').is_dir():
        raise RuntimeError('Execution/tests/audio/model are allowed only on Kaggle')


def config(run):
    return read(Path(run) / 'config.json')


def budget(run, extra=0):
    run = Path(run)
    limits = config(run)['limits']
    # Count phase artifacts and caches, excluding any separately managed runtime
    # directories declared by the experiment. The filesystem check still sees them.
    root = run.parent.parent
    runtime_dirs = set(limits.get('runtime_dirs', ()))
    used = 0
    for folder, dirs, files in os.walk(root):
        directory = Path(folder)
        if directory == root:
            dirs[:] = [name for name in dirs if name not in runtime_dirs]
        used += sum(path.stat().st_size for name in files if (path := directory / name).is_file())
    cap = limits['disk_bytes']
    if used + extra > cap:
        raise RuntimeError(f'Independent phase disk cap exceeded: used={used}, requested={extra}, cap={cap} bytes')
    free = shutil.disk_usage(root).free
    required = extra + limits['min_free_bytes']
    if free < required:
        raise RuntimeError(f'Insufficient free disk space: free={free}, required={required} bytes')


def selection(run):
    run = Path(run)
    for name, digest in read(run / 'code-hashes.json').items():
        if sha256(ROOT / name) != digest:
            raise RuntimeError(f'Execution source changed since initialization: {name}')
    seal = read(run / 'selection-seal.json')
    for name, digest in seal['files'].items():
        if sha256(run / name) != digest:
            raise RuntimeError(f'Frozen selection/config changed: {name}')
    return read(run / 'manifest.json')['samples']


def ordered(segments):
    return sorted(segments, key=lambda s: (s['start'], s['end'], s['utterance_id']))


def normalized(text):
    return ' '.join(normalize(text))
