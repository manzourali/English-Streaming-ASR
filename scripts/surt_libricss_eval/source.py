"""Verify a dedicated Icefall checkout; apply only existing sampler compatibility."""
import argparse
import subprocess
from pathlib import Path

from eval_common import ROOT, kaggle_only, read, sha256, write


def main():
    kaggle_only()
    parser = argparse.ArgumentParser()
    parser.add_argument('icefall', type=Path)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    pins = read(args.run / 'pins.json')
    base = read(args.run / 'base-pins.json')
    rev = subprocess.check_output(['git', '-C', str(args.icefall), 'rev-parse', 'HEAD'], text=True).strip()
    if rev != pins['icefall_revision']:
        raise ValueError('Dedicated Icefall revision mismatch')
    patch = ROOT / 'docs/patches/surt-simple-sampler.patch'
    if sha256(patch) != base['patch_sha256'][patch.name]:
        raise ValueError('Inherited sampler patch changed')
    original = 'egs/libricss/SURT/dprnn_zipformer/asr_datamodule.py'
    for name, expected in pins['source_sha256'].items():
        blob = subprocess.check_output(['git', '-C', str(args.icefall), 'show', f'HEAD:{name}'])
        import hashlib
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(f'Original upstream bytes differ: {name}')
    if sha256(args.icefall / original) == pins['source_sha256'][original]:
        subprocess.run(['git', '-C', str(args.icefall), 'apply', '--check', str(patch)], check=True)
        subprocess.run(['git', '-C', str(args.icefall), 'apply', str(patch)], check=True)
    if sha256(args.icefall / original) != base['patched_source_sha256']['asr_datamodule.py']:
        raise ValueError('Sampler patch not exactly inherited bytes')
    from source_audit import check
    check(args.icefall, args.run)
    result = dict(icefall_revision=rev, icefall_directory=str(args.icefall),
          source_sha256=pins['source_sha256'], sampler_patch_sha256=sha256(patch),
          pretrained_diagnostics_patch_applied=False)
    target = args.run / 'source-verified.json'
    if target.exists():
        if read(target) != result:
            raise RuntimeError('Existing source verification binds a different checkout; preserve it and use a fresh attempt')
    else:
        write(target, result)
    print(f'Pinned dedicated Icefall verified; only inherited sampler patch applied; {args.run / "source-verified.json"}')


if __name__ == '__main__':
    main()
