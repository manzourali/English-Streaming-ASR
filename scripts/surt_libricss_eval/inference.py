"""Actual pinned Icefall SURT Base, whole-file B=1 recognition, two branches."""
import argparse
import importlib.metadata
import inspect
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from eval_common import ROOT, budget, config, kaggle_only, read, selection, sha256, write


def timeout_handler(signum, frame):
    raise TimeoutError('Frozen per-sample inference wall time budget exceeded')


def require_fresh_inference(run):
    """Handle repeat clicks BEFORE imports, validation, writes or GPU work.

    A failed attempt remains failed. Re-running must reveal its first failure,
    not replace its marker or silently choose another set of predictions.
    """
    started = run / 'inference-started.json'
    failure = run / 'inference-failure.json'
    completed = run / 'inference-completed.json'
    if failure.exists():
        previous = read(failure)
        reason = str(previous.get('reason', 'see failure file'))
        if len(reason) > 1600:
            reason = reason[:1600] + ' ... [truncated; full original preserved in failure file]'
        raise SystemExit(
            f'Inference previously FAILED for {run.name}; no model was loaded or rerun. '
            f'Original failure ({previous.get("error_type", "unknown")}): {reason}. '
            f'Evidence: {failure}. Preserve this run and use cells 9/10; fix the original error before a fresh attempt. '
            'Do not delete inference-started.json to retry.')
    if completed.exists():
        previous = read(completed)
        print(f'Existing inference result retained for {run.name}: '
              f'{previous.get("success", "unknown")} completed, {previous.get("failed", "unknown")} failed. '
              f'No model load, no re-decode; continue with cells 9/10. Report: {completed}')
        return False
    if started.exists():
        raise SystemExit(
            f'Inference already STARTED for {run.name}, with no terminal result. '
            'It may still be running or may have been interrupted. No second model was loaded. '
            f'Inspect {run / "logs"} and preserve/archive the attempt; do not delete the marker.')
    leftovers = [run / name for name in ('runtime.json', 'checkpoint-contract.json', 'scoring-started.json')
                 if (run / name).exists()]
    leftovers += list((run / 'samples').glob('*/predictions.json'))
    if leftovers:
        raise SystemExit(f'Existing inference/scoring evidence without a start marker: {leftovers}. '
                         'No files overwritten; preserve/archive and use a fresh attempt.')
    return True


def audit(run, icefall, assets):
    sys.path.insert(0, str(ROOT / 'scripts/surt_base'))
    from dependencies import audit as dependency_audit, require
    report = dependency_audit()
    require(report)
    pins = read(run / 'pins.json')
    for package, version in pins['packages'].items():
        if importlib.metadata.version(package) != version:
            raise RuntimeError(f'Additional dependency drift: {package}')
    if sys.version_info[:3] != (3, 12, 10):
        raise RuntimeError('Expected Python 3.12.10')
    from source_audit import check as check_source
    check_source(icefall, run)
    base = read(run / 'base-pins.json')
    for rel, expected in base['assets'].items():
        if sha256(assets / rel) != expected:
            raise RuntimeError(f'Official English asset mismatch: {rel}')
    for rel, expected in pins['installed_source_sha256'].items():
        module = __import__(rel[:-3].replace('/', '.'), fromlist=['__file__'])
        if sha256(inspect.getfile(module)) != expected:
            raise RuntimeError(f'Installed source differs from inspected tag: {rel}')
    return report


def load(run, icefall, assets):
    dependency_report = audit(run, icefall, assets)
    import k2
    import torch
    import sentencepiece as spm
    from pretrained import get_parser
    from train import get_params, get_surt_model
    from icefall.utils import num_tokens

    cfg = config(run)
    dc = cfg['decode']
    if (dc['method'] != 'modified_beam_search' or dc['beam'] != 4
            or dc['precision'] != 'float32' or dc['batch_size'] != 1):
        raise ValueError('Primary method is frozen as B=1 FP32 modified_beam_search beam=4')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or torch.version.cuda != '12.1':
        raise RuntimeError('Expected one CUDA 12.1 GPU')
    tokens = assets / 'data/lang_bpe_500/tokens.txt'
    checkpoint_path = assets / 'exp/surt_base/pretrained.pt'
    argv = [*dc['model_args'], '--tokens', str(tokens), '--checkpoint', str(checkpoint_path),
            '--decoding-method', dc['method'], '--method', dc['method'], '--beam-size', '4', 'unused.wav']
    params = get_params()
    params.update(vars(get_parser().parse_args(argv)))
    table = k2.SymbolTable.from_file(str(tokens))
    sp = spm.SentencePieceProcessor(model_file=str(tokens.with_name('bpe.model')))
    params.blank_id, params.unk_id = table['<blk>'], table['<unk>']
    params.vocab_size = num_tokens(table) + 1
    if (params.blank_id != 0 or params.unk_id != 2 or params.vocab_size != 500
            or sp.get_piece_size() != 500 or params.feature_dim != 80 or params.num_channels != 2
            or any(table[i] != sp.id_to_piece(i) for i in range(500))):
        raise ValueError('English token identities/feature/branch contract mismatch')
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = get_surt_model(params)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    expected, actual = model.state_dict(), checkpoint['model']
    missing, extra = sorted(set(expected) - set(actual)), sorted(set(actual) - set(expected))
    shapes = {k: [list(expected[k].shape), list(actual[k].shape)]
              for k in expected.keys() & actual.keys() if expected[k].shape != actual[k].shape}
    contract = dict(missing=missing, unexpected=extra, shape_mismatches=shapes,
                    checkpoint_sha256=sha256(checkpoint_path), checkpoint_type='base, not adapted',
                    token_identity_verified=True, blank_id=0, unk_id=2, vocab_size=500,
                    model_arguments=argv, parameters=sum(p.numel() for p in model.parameters()))
    write(run / 'checkpoint-contract.json', contract)
    if missing or extra or shapes or not all(not v.is_floating_point() or torch.isfinite(v).all().item() for v in actual.values()):
        raise ValueError('Strict checkpoint contract failed')
    model.load_state_dict(actual, strict=True)
    model.to('cuda').eval()
    del checkpoint, actual
    write(run / 'runtime.json', dict(dependencies=dependency_report,
          gpu=torch.cuda.get_device_name(0), python=sys.version,
          torch=torch.__version__, cuda=torch.version.cuda,
          feature_contract='Lhotse 1.33 KaldifeatFbank defaults, 16kHz/80 bins/25ms/10ms/dither0/snip_edges false/high_freq -400; float32 no x32768',
          inference='whole-file B=1 bounded context; not live packet delivery',
          checkpoint_type='official SURT Base exp/surt_base/pretrained.pt; no adaptation',
          token_timing='upstream modified_beam_search emission indices, nominal 40ms grid; not word boundaries',
          source_hashes=read(run / 'pins.json')['source_sha256']))
    return model, params, table


def decode(model, params, features):
    import torch
    from beam_search import modified_beam_search
    x = features.unsqueeze(0)
    lengths = torch.tensor([features.shape[0]], device='cuda')
    b, t, f = x.shape
    if b != 1 or f != 80 or not torch.isfinite(x).all().item():
        raise ValueError('Invalid real fbank tensor')
    masks = model.mask_encoder(x).view(b, t, f, 2).unbind(dim=-1)
    h = torch.cat([x * m for m in masks], dim=0)
    encoded, encoded_lengths = model.encoder(x=h, x_lens=lengths.repeat(2))
    if model.joint_encoder_layer is not None:
        encoded = model.joint_encoder_layer(encoded)
    return modified_beam_search(model=model, encoder_out=encoded,
                                encoder_out_lens=encoded_lengths, beam=4,
                                temperature=1.0, return_timestamps=True)


def main():
    kaggle_only()
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('icefall', type=Path)
    p.add_argument('assets', type=Path)
    args = p.parse_args()
    run = args.run
    if not require_fresh_inference(run):
        return
    rows, cfg = selection(run), config(run)
    tests = read(run / 'tests-passed.json')
    if (tests.get('status') != 'passed' or tests.get('execution') != 'Kaggle only'
            or tests['test_source_sha256'] != sha256(ROOT / 'tests/test_surt_libricss_eval.py')):
        raise RuntimeError('Kaggle contract tests must pass for these exact test bytes before inference')
    # Record the attempt BEFORE any import/load so a failure remains visible.
    try:
        write(run / 'inference-started.json', dict(samples=len(rows), method=cfg['decode']))
    except FileExistsError:
        # Another process may have acquired the immutable marker after our check.
        require_fresh_inference(run)
        raise SystemExit('Concurrent inference start refused; preserve the first attempt.') from None
    if not rows:
        raise RuntimeError('No frozen eligible samples')
    signal.signal(signal.SIGALRM, timeout_handler)
    begin = time.monotonic()
    try:
        model, params, table = load(run, args.icefall, args.assets)
        import torch
        import soundfile as sf
        from lhotse.features.kaldifeat import KaldifeatFbank, KaldifeatFbankConfig
        fbank = KaldifeatFbank(KaldifeatFbankConfig(device='cuda'))
        success, failed = 0, 0
        for row in rows:
            folder = run / 'samples' / row['sample_id']
            folder.mkdir(parents=True, exist_ok=True)
            try:
                budget(run)
                if time.monotonic() - begin > cfg['limits']['inference_seconds']:
                    raise TimeoutError('Total inference budget exhausted')
                signal.alarm(min(cfg['limits']['per_sample_seconds'], max(1, int(cfg['limits']['inference_seconds'] - (time.monotonic() - begin)))))
                extraction = read(folder / 'extraction.json')
                wav = folder / 'input.wav'
                if sha256(wav) != extraction['input_sha256']:
                    raise RuntimeError('Listening audio differs from frozen inference input')
                wave, sr = sf.read(wav, dtype='float32')
                if sr != 16000 or wave.ndim != 1:
                    raise ValueError('Expected mono 16kHz real SDM input')
                with torch.inference_mode():
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    features = fbank.extract(torch.from_numpy(wave).to('cuda'), sr)
                    torch.cuda.synchronize()
                    feature_seconds = time.perf_counter() - start
                    for _ in range(cfg['decode']['warmup_passes']):
                        decode(model, params, features)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    result = decode(model, params, features)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                if len(result.hyps) != 2 or len(result.timestamps) != 2:
                    raise ValueError('Decoder did not return exactly two branches')
                branches = []
                for branch, (ids, frames) in enumerate(zip(result.hyps, result.timestamps)):
                    if len(ids) != len(frames):
                        raise ValueError('Emission/token count mismatch')
                    text = ''.join(table[i] for i in ids).replace('▁', ' ').strip()
                    branches.append(dict(branch=branch, raw_text=text,
                          tokens=[dict(token_id=int(i), branch=branch, emission_frame=int(t),
                                       emission_seconds=float(t) * 0.04) for i, t in zip(ids, frames)]))
                write(folder / 'predictions.json', dict(status='ok' if any(b['raw_text'] for b in branches) else 'empty',
                      branches=branches, empty_branch_count=sum(not b['raw_text'] for b in branches),
                      timing_provenance='pinned beam_search.modified_beam_search(return_timestamps=True); subsampled encoder emission index * 4 * 0.01s',
                      timing_is_word_boundary=False, fixed_speaker_identity=False,
                      feature_seconds=feature_seconds, decode_seconds=seconds,
                      feature_frames=int(features.shape[0]), feature_dimension=int(features.shape[1]),
                      input_duration_seconds=len(wave) / sr,
                      decode_rtf=seconds / row['duration'], feature_decode_rtf=(feature_seconds + seconds) / row['duration'],
                      warmup_passes=cfg['decode']['warmup_passes'],
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      input_sha256=sha256(wav)))
                for branch in branches:
                    with (folder / f'branch_{branch["branch"]}.txt').open('x') as stream:
                        stream.write(branch['raw_text'] + '\n')
                success += 1
                del features
            except Exception as error:
                failed += 1
                write(folder / 'decode-failure.json', dict(status='failed', error_type=type(error).__name__,
                      reason=str(error), timing=None, scoring_policy='two empty branches; count all reference words'))
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
            finally:
                signal.alarm(0)
        write(run / 'inference-completed.json', dict(success=success, failed=failed, samples=len(rows),
                                                    wall_seconds=time.monotonic() - begin))
        print(f'Inference: {success} completed, {failed} failed; {run / "samples"}')
    except Exception as error:
        write(run / 'inference-failure.json', dict(error_type=type(error).__name__, reason=str(error)))
        raise


if __name__ == '__main__':
    main()
