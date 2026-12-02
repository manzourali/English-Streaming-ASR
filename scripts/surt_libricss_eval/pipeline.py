"""Independent Kaggle stages; every stage leaves immutable, inspectable evidence."""
import argparse
import csv
import hashlib
import html
import os
import re
import shutil
import subprocess
import tarfile
import time
from collections import Counter
from pathlib import Path

from eval_common import ROOT, budget, config, kaggle_only, normalized, read, selection, sha256, write


def init(run):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run.name):
        raise ValueError('Unsafe Run ID')
    if run.exists():
        raise FileExistsError('Keep previous attempt; choose a fresh Run ID')
    run.mkdir(parents=True)
    (run / 'logs').mkdir()
    sources = {'config.json': ROOT / 'configs/surt_libricss_eval/evaluation.json',
               'data-input-settings.json': ROOT / 'configs/surt_libricss_eval/data-input.json',
               'model-download.json': ROOT / 'configs/surt_libricss_eval/model-download.json',
               'pins.json': ROOT / 'configs/surt_libricss_eval/pins.json',
               'base-pins.json': ROOT / 'configs/surt_base/pins.json'}
    for name, path in sources.items():
        shutil.copyfile(path, run / name)
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('Run exact pushed clean checkout; preserve edits separately')
    files = [*sorted((ROOT / 'scripts/surt_libricss_eval').glob('*.py')),
             ROOT / 'scripts/surt_libricss_eval/env.sh', ROOT / 'scripts/surt_libricss_eval/cell.sh',
             ROOT / 'scripts/surt_base/common.py',
             ROOT / 'scripts/surt_base/dependencies.py', ROOT / 'tests/test_surt_libricss_eval.py',
             ROOT / 'configs/surt_base/requirements-kaggle.txt',
             ROOT / 'configs/surt_base/pins.json',
             ROOT / 'configs/surt_libricss_eval/evaluation.json',
             ROOT / 'configs/surt_libricss_eval/data-input.json',
             ROOT / 'configs/surt_libricss_eval/model-download.json',
             ROOT / 'configs/surt_libricss_eval/pins.json',
             ROOT / 'configs/surt_libricss_eval/source-evidence.json',
             ROOT / 'configs/surt_libricss_eval/requirements-extra.txt',
             ROOT / 'docs/patches/surt-simple-sampler.patch',
             ROOT / 'docs/KAGGLE_SURT_LIBRICSS_EVAL_RUNBOOK_FA.md',
             ROOT / 'docs/SURT_LIBRICSS_EVAL_INPUT_CONTRACT_FA.md',
             ROOT / 'docs/experiments/surt_libricss_eval_preparation_2026-12-02.md']
    write(run / 'code-hashes.json', {str(p.relative_to(ROOT)): sha256(p) for p in files})
    for p in files:
        dest = run / 'source' / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    write(run / 'run.json', dict(project_commit=commit, run_id=run.name,
          phase='English LibriCSS evaluation', gate_2='UNCHANGED_OPEN',
          network_policy='zero dataset network; official Base assets may be fetched under model-download.json and separate persistent weight ledger'))
    # Persistent across attempts, never reset/delete it to bypass a failed run.
    cache = run.parent.parent / 'cache'
    cache.mkdir(exist_ok=True)
    ledger = cache / 'ledger.jsonl'
    if ledger.exists():
        previous = '0' * 64
        for line in ledger.read_text().splitlines():
            record = __import__('json').loads(line)
            digest = record.pop('entry_sha256')
            if record['previous_sha256'] != previous or hashlib.sha256(__import__('json').dumps(record, sort_keys=True).encode()).hexdigest() != digest:
                raise ValueError('Corrupt ledger; do not delete; recover private restart')
            previous = digest
    else:
        if any(cache.iterdir()):
            raise RuntimeError('Missing ledger in nonempty cache; restore it')
        previous = '0' * 64
    record = dict(run_id=run.name, previous_sha256=previous, project_commit=commit,
                  network_bytes=0, requests=0, historical_input_transfer_bytes=None,
                  policy='initialization process only; model traffic tracked in weight-download-ledger.jsonl; prior input provisioning not measured')
    record['entry_sha256'] = hashlib.sha256(__import__('json').dumps(record, sort_keys=True).encode()).hexdigest()
    with ledger.open('a') as stream:
        stream.write(__import__('json').dumps(record, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    write(run / 'ledger-checkpoint.json', dict(path=str(ledger), sha256=sha256(ledger),
                                             network_bytes=0, requests=0))
    print(f'Initialized fresh {run.name}; dataset network cap 0; official model download has a separate bounded ledger; {run}')


def extract(run):
    import inspect
    import importlib.metadata
    import numpy as np
    import soundfile as sf
    from lhotse.augmentation.loudness import normalize_loudness
    from selection import transcript
    cfg, rows = config(run), selection(run)
    for package in ('lhotse', 'pyloudnorm', 'future'):
        if importlib.metadata.version(package) != read(run / 'pins.json')['packages'][package]:
            raise RuntimeError(f'Loudness dependency drift: {package}')
    if sha256(inspect.getfile(normalize_loudness)) != read(run / 'pins.json')['installed_source_sha256']['lhotse/augmentation/loudness.py']:
        raise RuntimeError('Loudness implementation differs from inspected source')
    write(run / 'extraction-started.json', dict(samples=len(rows)))
    success, failed, pcm_seen = 0, 0, {}
    for row in rows:
        folder = run / 'samples' / row['sample_id']
        folder.mkdir(parents=True)
        # Reference always exists even if extraction fails: never lose denominator.
        write(folder / 'reference.json', dict(sample_id=row['sample_id'],
              time_origin='seconds relative to crop; ground truth, not predicted',
              segments=row['segments'], offset_in_source=row['offset']))
        (folder / 'reference.txt').write_text('\n'.join(
            f"[{s['start']:.3f}–{s['end']:.3f}] reference speaker {s['speaker']}: {s['raw_text']}"
            for s in row['segments']) + '\n')
        try:
            budget(run, int(row['duration'] * 16000 * 8) + 4096)
            source = Path(row['source_file'])
            if sha256(source) != row['source_sha256'] or sha256(row['transcript_file']) != row['transcript_sha256']:
                raise RuntimeError('Source changed since selection')
            all_segments = transcript(Path(row['transcript_file']))
            start = round(row['offset'] * 16000)
            end = round((row['offset'] + row['duration']) * 16000)
            # At official 16kHz, half-sample tolerance only accommodates rounding.
            present = [s for s in all_segments if s['end'] > start / 16000 + 0.5 / 16000
                       and s['start'] < end / 16000 - 0.5 / 16000]
            if ({s['utterance_id'] for s in present} != {s['utterance_id'] for s in row['segments']}
                    or any(s['start'] < start / 16000 - 0.5 / 16000 or s['end'] > end / 16000 + 0.5 / 16000 for s in present)):
                raise ValueError('Incomplete/interfering reference or clipped active sentence')
            with sf.SoundFile(source) as stream:
                if stream.samplerate != 16000 or stream.channels != 7 or end > len(stream):
                    raise ValueError('Actual source header violates SDM/provenance contract')
                stream.seek(start)
                wave = stream.read(end - start, dtype='float32', always_2d=True)[:, 0]
            if len(wave) != end - start or not np.isfinite(wave).all():
                raise ValueError('Truncated/nonfinite source audio')
            pcm_sha = hashlib.sha256(wave.astype('<f4').tobytes()).hexdigest()
            if pcm_sha in pcm_seen:
                raise ValueError(f'Duplicate selected PCM: {pcm_seen[pcm_sha]}; no replacement')
            pcm_seen[pcm_sha] = row['sample_id']
            # Match recipe SDM preparation. Preserve float32 peaks without clipping.
            wave = normalize_loudness(wave[None, :], target=-23.0, sampling_rate=16000)[0]
            if not np.isfinite(wave).all():
                raise ValueError('Nonfinite loudness-normalized waveform')
            temporary = folder / 'input.partial.wav'
            sf.write(temporary, wave, 16000, subtype='FLOAT')
            os.link(temporary, folder / 'input.wav')
            temporary.unlink()
            write(folder / 'extraction.json', dict(input_sha256=sha256(folder / 'input.wav'),
                  source_sha256=row['source_sha256'], source_channel=0, start_frame=start, end_frame=end,
                  sample_rate=16000, channels=1, duration=len(wave) / 16000,
                  source_crop_pcm_sha256=pcm_sha, loudness_lufs=-23.0,
                  transform='pinned Lhotse normalize_loudness/pyloudnorm; no resampling/channel averaging',
                  peak_amplitude=float(np.max(np.abs(wave))), is_real_inference_input=True))
            success += 1
        except Exception as error:
            failed += 1
            write(folder / 'extraction-failure.json', dict(error_type=type(error).__name__, reason=str(error)))
    write(run / 'extraction-completed.json', dict(success=success, failed=failed, samples=len(rows),
          duplicate_check='exact pre-normalization selected PCM; reencoded/trimmed equivalence unproven'))
    print(f'Audio extraction: {success} saved, {failed} failed; references retained for all; {run / "samples"}')


def score(run):
    if not (run / 'selection-seal.json').is_file():
        print(f'Scoring SKIPPED: no frozen selection for {run.name}. '
              'No sample denominator exists; no WER was computed. '
              f'Run archive cell 10 to preserve early-stage failure evidence: {run}')
        return
    from scoring import aggregate, orc_wer, pi_wer
    rows = selection(run)
    write(run / 'scoring-started.json', dict(samples=len(rows)))
    results = []
    for row in rows:
        folder = run / 'samples' / row['sample_id']
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'predictions.json'
        if path.is_file():
            pred = read(path)
            if len(pred['branches']) != 2 or [b['branch'] for b in pred['branches']] != [0, 1]:
                raise ValueError('Malformed branch output')
            hyps = [b['raw_text'] for b in pred['branches']]
            status, failure = pred['status'], None
        else:
            hyps, status = ['', ''], 'failed'
            failure = next((read(folder / name) for name in ['decode-failure.json', 'extraction-failure.json'] if (folder / name).is_file()),
                           dict(reason='Decode not produced; inspect run-level failure and cell logs'))
            write(path, dict(status='failed', branches=[dict(branch=i, raw_text='', tokens=None) for i in range(2)],
                  timing_provenance=None, timing=None, fixed_speaker_identity=False,
                  scoring_fallback=True, failure=failure))
        for i, hyp in enumerate(hyps):
            bp = folder / f'branch_{i}.txt'
            if bp.exists() and bp.read_text().rstrip('\n') != hyp:
                raise ValueError('Branch file differs from predictions.json')
            if not bp.exists():
                bp.write_text(hyp + '\n')
        if not (folder / 'reference.json').exists():
            write(folder / 'reference.json', dict(time_origin='ground truth relative to crop', segments=row['segments']))
            (folder / 'reference.txt').write_text('\n'.join(s['raw_text'] for s in row['segments']) + '\n')
        result = dict(sample_id=row['sample_id'], condition=row['condition'], duration=row['duration'],
                      reference_speakers=len(row['speakers']), overlap_over_crop=row['overlap_over_crop'],
                      status=status, failure=failure, empty_branch_count=sum(not normalized(h) for h in hyps),
                      orc=orc_wer(row['segments'], hyps), pi=pi_wer(row['segments'], hyps))
        write(folder / 'scores.json', result)
        results.append(result)
    groups = {'all': results, 'overlap': [r for r in results if r['condition'].startswith('OV')],
              'controls': [r for r in results if not r['condition'].startswith('OV')]}
    groups.update({k: [r for r in results if r['condition'] == k] for k in config(run)['targets']})
    all_decoded = bool(rows) and all(r['status'] in ('ok', 'empty') for r in results)
    technical_complete = all_decoded and all((run / name).is_file() for name in (
        'runtime.json', 'source-verified.json', 'tests-passed.json', 'inference-completed.json', 'extraction-completed.json'))
    summary = dict(phase='English LibriCSS evaluation', primary_metric='ORC-WER',
          scoring_status='completed', all_samples_decoded=all_decoded,
          technical_pipeline='completed_requires_review' if technical_complete else 'incomplete_or_blocked',
          recognition_quality='requires listening and transcript review', paper_reproduction=False,
          checkpoint_type='official SURT Base, not adapted', gate_2='UNCHANGED_OPEN',
          total_samples=len(results), statuses=dict(Counter(r['status'] for r in results)),
          empty_branches_including_failure_fallback=sum(r['empty_branch_count'] for r in results),
          groups={k: dict(samples=len(rs), audio_seconds=sum(r['duration'] for r in rs),
                         statuses=dict(Counter(r['status'] for r in rs)),
                         orc=aggregate(rs, 'orc'), pi=aggregate(rs, 'pi')) for k, rs in groups.items()},
          both_speech_recognized='UNREVIEWED: two nonempty branches do not establish this',
          speaker_diarization=False, word_timestamps=False,
          limitations=['reference segmentation', 'seeded availability-biased small subset',
                       'not adapted model/paper protocol', 'failures counted as empty hypotheses',
                       'branch identities are not persistent speakers'])
    write(run / 'summary.json', summary)
    with (run / 'results.csv').open('x', newline='') as stream:
        fields = ['sample_id', 'condition', 'duration', 'reference_speakers', 'overlap_over_crop', 'status', 'empty_branch_count']
        fields += [f'{m}_{k}' for m in ['orc', 'pi'] for k in ['wer', 'errors', 'substitutions', 'deletions', 'insertions', 'words']]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({**{k: row[k] for k in fields[:7]},
                             **{f'{m}_{k}': row[m].get(k) for m in ['orc', 'pi'] for k in ['wer', 'errors', 'substitutions', 'deletions', 'insertions', 'words']}})
    report(run, rows, results, summary)
    print(f'Scored {len(results)} samples, including failures={summary["statuses"].get("failed", 0)}; ORC={summary["groups"]["all"]["orc"]["wer"]}; {run / "index.html"}')


def report(run, rows, results, summary):
    esc = lambda value: html.escape(str(value))
    cards = []
    for row, result in zip(rows, results):
        folder = run / 'samples' / row['sample_id']
        pred = read(folder / 'predictions.json')
        ref = '\n'.join(f"{s['start']:.3f}–{s['end']:.3f} reference speaker {s['speaker']}: {s['raw_text']}" for s in row['segments'])
        audio = f'<audio controls preload="none" src="samples/{row["sample_id"]}/input.wav"></audio>' if (folder / 'extraction.json').exists() else '<strong>Audio unavailable: extraction failed</strong>'
        branches = ''.join(f'<div><h3>branch_{i} (speaker-agnostic)</h3><pre>{esc(b["raw_text"])}</pre></div>' for i, b in enumerate(pred['branches']))
        cards.append(f'<section><h2>{esc(row["sample_id"])} — {esc(row["condition"])} — {esc(result["status"])}</h2>{audio}<p>session{row["session"]}; duration {row["duration"]:.3f}s; crop overlap {row["overlap_over_crop"]:.3%}; two distinct reference speakers</p><div class="grid"><div><h3>Ground-truth reference times</h3><pre>{esc(ref)}</pre></div>{branches}</div><details><summary>Scores / scoring oracle (not diarization)</summary><pre>{esc(__import__("json").dumps(result, ensure_ascii=False, indent=2))}</pre></details><details><summary>Model token emissions (not word boundaries)</summary><pre>{esc(__import__("json").dumps(pred, ensure_ascii=False, indent=2))}</pre></details></section>')
    (run / 'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>English LibriCSS evaluation</title><style>body{font:16px system-ui;margin:2rem;background:#f4f6fa}section{background:white;padding:1rem;margin:1rem 0;border-radius:8px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}audio{width:100%}@media(max-width:800px){.grid{grid-template-columns:1fr}}</style><h1>English LibriCSS evaluation — private listening</h1><p>Real SDM channel 0, −23 LUFS; reference-segmented whole-file recognition. Two branches are not fixed speakers. Oracle assignment belongs to scorer. Token emission is not word onset/end.</p>' + ''.join(cards) + '</html>')
    def pct(metric):
        return 'N/A' if metric['wer'] is None else f'{metric["wer"]:.2%}'
    lines = ['# نتیجهٔ ارزیابی مستقل انگلیسی LibriCSS', '',
             'مدل: checkpoint رسمی SURT Base آزمون 1A با tokenizer انگلیسی؛ بدون adaptation. روش اصلی: modified_beam_search، beam=4، FP32 و B=1.',
             'داده: SDM کانال صفر با loudness برابر −23 LUFS؛ session0 حذف شده؛ انتخاب پیش از inference و با segmentation مرجع. این آزمون، مکالمهٔ پیوستهٔ بدون مرزبندی یا بازتولید مقاله نیست.', '',
             f'نمونه‌های فریز‌شده: {len(rows)}؛ وضعیت اجرا: {summary["statuses"]}.',
             'هر شکست decode با دو hypothesis خالی در مخرج باقی مانده است. خطای زیرساخت را از ضعف recognition تفکیک کنید.', '']
    for group, value in summary['groups'].items():
        lines.append(f'- {group}: n={value["samples"]}؛ ORC-WER={pct(value["orc"])}؛ PI-WER={pct(value["pi"])}؛ reference words={value["orc"]["words"]}')
    lines += ['', 'آیا هر دو گفتار در متن دیده می‌شوند؟ هنوز بازبینی شنیداری نشده؛ تعداد شاخهٔ غیرخالی برای پاسخ کافی نیست.',
              'خروجی دو جریان متن است؛ هویت ثابت گوینده و مرز زمانی کلمه تولید نشده‌اند. emission توکن روی grid اسمی ثبت شده و تخصیص oracle صرفاً متعلق به scorer است.',
              f'صوت و متن همهٔ نمونه‌ها: `{run / "samples"}`؛ نمای شنیداری: `{run / "index.html"}`.',
              'پذیرش فنی و کیفیت recognition نیازمند بازبینی همین خروجی‌ها هستند؛ کامل‌شدن scoring پذیرش خودکار نیست. کمبود نمونه/جلسه در selection-report.json ثبت شده است.',
              'در کیفیت ضعیف، ابتدا hash وزن/tokenizer، SDM و loudness، feature contract، alignment مرجع، beam/context و scorer را بررسی کنید؛ داده یا روش را با مشاهدهٔ test تغییر ندهید.',
              'gate فارسی مرحلهٔ ۲ بدون تغییر OPEN است؛ این فاز مجوز آموزش یا مرحلهٔ ۳ نیست.']
    (run / 'report.fa.md').write_text('\n'.join(lines) + '\n')


def archive(run, assets=None):
    """Explicit public-safe allowlist, private listening, private restart.

    No logs/manifests/transcripts in public review. Logs may contain private text.
    """
    started = time.monotonic()
    cfg = config(run)
    base = run.parent.parent
    out = base / 'archives'
    out.mkdir(exist_ok=True)
    suffix = f'{time.time_ns()}'
    review = out / f'{run.name}-review-{suffix}.tar.gz'
    listening = out / f'{run.name}-listening-PRIVATE-{suffix}.tar.gz'
    restart = out / f'{run.name}-restart-PRIVATE-{suffix}.tar.gz'
    budget(run)
    def pack(destination, files, cap):
        # Reserve worst-case uncompressed bytes plus tar overhead before writing.
        files = [(p, name) for p, name in files if p.is_file()]
        unique = {}
        for path, name in files:
            if name in unique and sha256(unique[name]) != sha256(path):
                raise ValueError('Conflicting duplicate archive member')
            unique[name] = path
        files = [(p, name) for name, p in unique.items()]
        estimate = sum(p.stat().st_size + 1024 for p, _ in files) + 10240
        budget(run, estimate)
        if estimate > cap:
            raise RuntimeError(f'Archive cap exceeded before creation: {destination}')
        with tarfile.open(destination, 'x:gz') as tar:
            for p, name in files:
                if time.monotonic() - started > cfg['limits']['archive_seconds']:
                    raise TimeoutError('Archive wall time cap reached; partial archive preserved')
                tar.add(p, arcname=name, recursive=False)
    status_path = out / f'{run.name}-review-status-{suffix}.json'
    presence = {name: (run / name).is_file() for name in (
        'tests-passed.json', 'source-verified.json', 'selection-seal.json',
        'extraction-completed.json', 'inference-started.json', 'runtime.json',
        'inference-completed.json', 'inference-failure.json', 'summary.json',
        'asset-blocker.json', 'data-blocker.json')}
    write(status_path, dict(phase='English LibriCSS evaluation', artifacts_present=presence,
          technical_acceptance='REVIEW_REQUIRED; presence is not a passed gate',
          recognition_quality='UNREVIEWED', paper_reproduction=False, gate_2='UNCHANGED_OPEN'))
    public = ['config.json', 'model-download.json', 'pins.json', 'base-pins.json', 'code-hashes.json',
              'run.json', 'selection-report.json', 'extraction-completed.json',
              'inference-completed.json', 'summary.json', 'results.csv', 'report.fa.md',
              'tests-passed.json']
    files = [(status_path, 'review-status.json')] + [(run / n, n) for n in public]
    files += [(p, str(p.relative_to(run))) for p in sorted((run / 'source').rglob('*')) if p.is_file()]
    pack(review, files, cfg['limits']['max_review_bytes'])
    private = ['manifest.json', 'selection-seal.json', 'inventory.json', 'index.html',
               'config.json', 'pins.json', 'base-pins.json', 'summary.json', 'results.csv', 'report.fa.md']
    files = [(run / n, n) for n in private]
    files += [(p, str(p.relative_to(run))) for p in sorted((run / 'samples').rglob('*')) if p.is_file()]
    pack(listening, files, cfg['limits']['disk_bytes'])
    with tarfile.open(listening) as tar:
        actual = set(tar.getnames())
    expected_audio = {str(p.relative_to(run)) for p in (run / 'samples').glob('*/input.wav')}
    if not expected_audio.issubset(actual):
        raise RuntimeError('Private listening archive is missing available input audio')
    files = [(p, str(p.relative_to(base))) for p in sorted(run.rglob('*')) if p.is_file()]
    files += [(p, str(p.relative_to(base))) for p in sorted((base / 'cache').rglob('*')) if p.is_file()]
    if assets is not None:
        for rel, expected in read(run / 'base-pins.json')['assets'].items():
            path = assets / rel
            if sha256(path) != expected:
                raise ValueError('Cannot archive mismatched English weights/tokenizer')
            files.append((path, 'cache/model/' + rel))
    pack(restart, files, cfg['limits']['disk_bytes'])
    index = out / f'{run.name}-archive-index-{suffix}.json'
    write(index, dict(
          files={str(p): dict(bytes=p.stat().st_size, sha256=sha256(p)) for p in [review, listening, restart]},
          listening_audio_files=len(expected_audio), restart_has_model=assets is not None,
          environment_restore='pinned requirements + dedicated Icefall revision + saved source; venv not archived',
          data_restore='frozen selected input.wav and references included; raw source mount must be reattached for new selection',
          privacy='listening/restart are private; public review is allowlisted; publication requires terms review'))
    paths = dict(review=str(review), private_listening=str(listening), private_restart=str(restart),
                 archive_index=str(index), run=str(run), samples=str(run / 'samples'),
                 manifest=str(run / 'manifest.json'), config=str(run / 'config.json'),
                 html=str(run / 'index.html'), csv=str(run / 'results.csv'),
                 summary=str(run / 'summary.json'), persian_report=str(run / 'report.fa.md'))
    write(out / f'{run.name}-output-paths-{suffix}.json', paths)
    print(f'Archived review + PRIVATE listening ({len(expected_audio)} WAVs) + PRIVATE restart; actual paths (some run outputs may be absent on failure):')
    print(__import__('json').dumps(paths, ensure_ascii=False))


def restore(archive_path, expected_sha256):
    """Restore only bounded regular files, never overwrite a different ledger/run."""
    base = Path('/kaggle/working/surt-libricss-eval')
    base.mkdir(exist_ok=True)
    if not re.fullmatch('[0-9a-f]{64}', expected_sha256) or sha256(archive_path) != expected_sha256:
        raise ValueError('Private restart hash mismatch; use archive-index JSON')
    cfg = read(ROOT / 'configs/surt_libricss_eval/evaluation.json')
    with tarfile.open(archive_path) as tar:
        members = tar.getmembers()
        if len({m.name for m in members}) != len(members):
            raise ValueError('Duplicate restart member names')
        if sum(m.size + 1024 for m in members) > cfg['limits']['disk_bytes']:
            raise ValueError('Restart exceeds independent disk cap')
        pending = []
        for member in members:
            rel = Path(member.name)
            if not member.isfile() or rel.is_absolute() or '..' in rel.parts or rel.parts[0] not in ('runs', 'cache'):
                raise ValueError('Unsafe restart member')
            destination = base / rel
            if not destination.resolve().is_relative_to(base.resolve()):
                raise ValueError('Restart destination escapes phase')
            if destination.exists():
                import hashlib
                if sha256(destination) != hashlib.sha256(tar.extractfile(member).read()).hexdigest():
                    raise FileExistsError('Restart would overwrite existing evidence/cache; preserve both and review')
            else:
                pending.append((member, destination))
        extra = sum(m.size + 1024 for m, _ in pending)
        used = sum(p.stat().st_size for p in base.rglob('*') if p.is_file())
        if used + extra > cfg['limits']['disk_bytes'] or shutil.disk_usage(base).free < extra + cfg['limits']['min_free_bytes']:
            raise RuntimeError('Insufficient bounded disk for restore')
        for member, destination in pending:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as stream:
                shutil.copyfileobj(tar.extractfile(member), stream)
    print(f'Restored {len(pending)} private restart files; exact existing files preserved; {base}')


def main():
    kaggle_only()
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['init', 'extract', 'score', 'archive', 'restore'])
    parser.add_argument('run', type=Path)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--sha256')
    args = parser.parse_args()
    if args.stage == 'restore':
        restore(args.run, args.sha256 or '')
    elif args.stage == 'archive':
        archive(args.run, args.assets)
    else:
        globals()[args.stage](args.run)


if __name__ == '__main__':
    main()
