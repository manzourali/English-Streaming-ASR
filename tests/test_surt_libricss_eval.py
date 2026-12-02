"""Software fixtures only, not ASR evidence. Execution authorized only on Kaggle."""
import sys
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts/surt_libricss_eval'
sys.path.insert(0, str(SCRIPTS))
from eval_common import kaggle_only
from scoring import aggregate, orc_wer, pi_wer
from selection import candidates, choose, overlap


def seg(start, speaker, text, end=None):
    return dict(start=start, end=start + 1 if end is None else end,
                speaker=speaker, raw_text=text, normalized_text=text.upper(),
                utterance_id=f'{speaker}-{start}')


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kaggle_only()

    def test_branch_swap(self):
        refs = [seg(0, 'a', 'HELLO WORLD'), seg(2, 'b', 'GOOD MORNING')]
        for hypotheses in [['HELLO WORLD', 'GOOD MORNING'], ['GOOD MORNING', 'HELLO WORLD']]:
            self.assertEqual(pi_wer(refs, hypotheses)['errors'], 0)
            self.assertEqual(orc_wer(refs, hypotheses)['errors'], 0)

    def test_empty_is_deletions_not_omission(self):
        refs = [seg(0, 'a', 'ONE TWO'), seg(2, 'b', 'THREE')]
        for metric in (orc_wer, pi_wer):
            result = metric(refs, ['', ''])
            self.assertEqual((result['deletions'], result['words'], result['wer']), (3, 3, 1.0))

    def test_reference_order_and_boundary(self):
        refs = [seg(4, 'b', 'THREE'), seg(2, 'a', 'TWO'), seg(0, 'a', 'ONE')]
        self.assertEqual(orc_wer(refs, ['ONE TWO', 'THREE'])['errors'], 0)
        self.assertEqual(pi_wer(refs, ['ONE TWO', 'THREE'])['errors'], 0)
        self.assertGreater(orc_wer(refs, ['TWO ONE', 'THREE'])['errors'], 0)

    def test_more_than_two_speakers(self):
        refs = [seg(0, 'a', 'ONE'), seg(2, 'b', 'TWO'), seg(4, 'c', 'THREE')]
        self.assertIsNone(pi_wer(refs, ['ONE TWO', 'THREE'])['wer'])
        self.assertEqual(orc_wer(refs, ['ONE TWO', 'THREE'])['errors'], 0)

    def test_pi_is_not_orc(self):
        refs = [seg(0, 'a', 'ONE TWO'), seg(2, 'b', 'FIVE SIX'), seg(4, 'a', 'THREE FOUR')]
        hypotheses = ['ONE TWO FIVE SIX', 'THREE FOUR']
        self.assertEqual(orc_wer(refs, hypotheses)['wer'], 0)
        self.assertGreater(pi_wer(refs, hypotheses)['wer'], 0)

    def test_both_sides_share_normalization(self):
        refs = [seg(0, 'a', "It's, a TEST!"), seg(2, 'b', 'Hello?')]
        self.assertEqual(orc_wer(refs, ["IT'S A TEST", 'hello'])['errors'], 0)

    def test_micro_average_includes_failed(self):
        refs = [seg(0, 'a', 'ONE TWO'), seg(2, 'b', 'THREE')]
        result = aggregate([dict(orc=orc_wer(refs, ['', ''])),
                            dict(orc=orc_wer(refs, ['ONE TWO', 'THREE']))], 'orc')
        self.assertEqual((result['words'], result['wer']), (6, 0.5))


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kaggle_only()

    def test_distinct_speakers_not_peak_concurrency(self):
        cfg = dict(min_duration=10, max_duration=60, distinct_speakers=2)
        refs = [seg(0, 'a', 'ONE', 8), seg(5, 'b', 'TWO', 14), seg(12, 'c', 'THREE', 20)]
        self.assertEqual(overlap(refs, 20)['max_simultaneous_speakers'], 2)
        self.assertEqual(list(candidates(refs, cfg, 'OV20')), [])

    def test_no_interferer_or_partial_sentence_dropped(self):
        cfg = dict(min_duration=10, max_duration=60, distinct_speakers=2)
        refs = [seg(0, 'a', 'ONE', 8), seg(6, 'b', 'TWO', 15), seg(14, 'a', 'THREE', 22)]
        rows = list(candidates(refs, cfg, 'OV20'))
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0]['segments']), 3)
        self.assertEqual(rows[0]['duration'], 22)

    def test_overlap_denominator_and_repeated_same_speaker(self):
        refs = [seg(0, 'a', 'ONE', 10), seg(2, 'a', 'TWO', 4), seg(5, 'b', 'THREE', 15)]
        result = overlap(refs, 20)
        self.assertEqual(result['overlap_seconds'], 5)
        self.assertEqual(result['overlap_over_crop'], 0.25)
        self.assertAlmostEqual(result['overlap_over_speech'], 1 / 3)

    def test_seeded_selection_is_stable_and_deduplicates(self):
        cfg = dict(seed=3, targets={'OV20':2})
        def pool():
            return [dict(recording_id='OV20_session1', session=1, condition='OV20', offset=0,
                         duration=15, segments=[seg(0, 'a', 'ONE')]),
                    dict(recording_id='OV20_session1', session=1, condition='OV20', offset=5,
                         duration=15, segments=[seg(5, 'b', 'TWO')])]
        first, _ = choose(pool(), cfg)
        second, _ = choose(list(reversed(pool())), cfg)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 1)


class InferenceLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kaggle_only()

    def test_scoring_before_selection_skips_without_creating_metrics(self):
        from unittest.mock import patch
        import pipeline
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            with patch.object(pipeline, 'selection', side_effect=AssertionError('no selection should be read')):
                pipeline.score(run)
                pipeline.score(run)
            self.assertEqual(list(run.iterdir()), [])

    def test_failed_retry_exposes_original_failure_without_writes_or_model_load(self):
        from unittest.mock import patch
        import inference
        from eval_common import write
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            write(run / 'inference-started.json', dict(samples=28))
            write(run / 'inference-failure.json', dict(error_type='RuntimeError', reason='original source mismatch'))
            original = {p.name: p.read_bytes() for p in run.iterdir()}
            with patch.object(sys, 'argv', ['inference.py', str(run), '/unused/icefall', '/unused/assets']), \
                 patch.object(inference, 'load', side_effect=AssertionError('must not load')), \
                 patch.object(inference, 'selection', side_effect=AssertionError('must not validate a new attempt')):
                for _ in range(2):
                    with self.assertRaisesRegex(SystemExit, 'original source mismatch'):
                        inference.main()
            self.assertEqual({p.name: p.read_bytes() for p in run.iterdir()}, original)

    def test_active_start_is_not_retried_and_completed_result_is_reused(self):
        from unittest.mock import patch
        import inference
        from eval_common import write
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            write(run / 'inference-started.json', dict(samples=28))
            with self.assertRaisesRegex(SystemExit, 'may still be running'):
                inference.require_fresh_inference(run)
            write(run / 'inference-completed.json', dict(success=28, failed=0))
            original = {p.name: p.read_bytes() for p in run.iterdir()}
            with patch.object(sys, 'argv', ['inference.py', str(run), '/unused/icefall', '/unused/assets']), \
                 patch.object(inference, 'load', side_effect=AssertionError('must not load')), \
                 patch.object(inference, 'selection', side_effect=AssertionError('must not validate a new attempt')):
                inference.main()
            self.assertEqual({p.name: p.read_bytes() for p in run.iterdir()}, original)

    def test_immutable_write_collision_leaves_no_new_partial(self):
        from eval_common import write
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            path = run / 'artifact.json'
            write(path, dict(original=True))
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                write(path, dict(original=False))
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(run.iterdir()), [path])


class SourceAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kaggle_only()

    def fixture(self, temporary, links=False):
        import hashlib
        import subprocess
        from source_audit import SAMPLER
        root = Path(temporary)
        sampler = root / SAMPLER
        sampler.parent.mkdir(parents=True)
        sampler.write_text('original_sampler = True\n')
        model = root / 'model.py'
        model.write_text('original_model = True\n')
        if links:
            (root / 'alias.py').symlink_to('model.py')
            (root / 'shared').mkdir()
            (root / 'shared/helper.py').write_text('shared_helper = True\n')
            (root / 'shared_alias').symlink_to('shared', target_is_directory=True)
        def git(*args):
            return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
        git('init', '-q')
        git('add', '.')
        git('-c', 'user.name=Software Fixture', '-c', 'user.email=fixture@example.invalid',
            '-c', 'commit.gpgsign=false', 'commit', '-qm', 'software fixture')
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        pins = dict(icefall_revision=git('rev-parse', 'HEAD'),
                    source_sha256={SAMPLER: digest(sampler), 'model.py': digest(model)})
        sampler.write_text('patched_sampler = True\n')
        base = dict(patched_source_sha256={'asr_datamodule.py': digest(sampler)})
        return root, pins, base

    def test_permission_normalization_preserves_content_contract(self):
        from source_audit import collect
        with tempfile.TemporaryDirectory() as temporary:
            root, pins, base = self.fixture(temporary)
            (root / 'model.py').chmod(0o755)
            report = collect(root, pins, base)
            self.assertEqual(report['status'], 'passed')
            self.assertEqual(report['source_hash_mismatches'], [])
            (root / 'model.py').write_text('different_model = True\n')
            self.assertEqual(collect(root, pins, base)['status'], 'blocked')

    def test_fresh_checkout_restores_links_from_git_objects_without_touching_bad_seed(self):
        from source_checkout import build
        from source_audit import collect, SAMPLER
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            seed, pins, base = self.fixture(root / 'seed', links=True)
            # Simulate archive/restoration replacing links with link-text files.
            (seed / 'alias.py').unlink()
            (seed / 'alias.py').write_text('model.py')
            (seed / 'shared_alias').unlink()
            (seed / 'shared_alias').write_text('shared')
            run = root / 'phase/runs/fresh'
            run.mkdir(parents=True)
            cfg = json.loads((SCRIPTS.parents[1] / 'configs/surt_libricss_eval/evaluation.json').read_text())
            (run / 'config.json').write_text(json.dumps(cfg))
            (run / 'pins.json').write_text(json.dumps(pins))
            destination = root / 'phase/source-trees/fresh/icefall'
            build(seed, destination, run)
            self.assertTrue((destination / 'alias.py').is_symlink())
            self.assertTrue((destination / 'shared_alias').is_symlink())
            self.assertEqual((destination / 'alias.py').read_bytes(), (destination / 'model.py').read_bytes())
            self.assertEqual((seed / 'alias.py').read_text(), 'model.py')
            self.assertFalse((seed / 'shared_alias').is_symlink())
            (destination / SAMPLER).write_text('patched_sampler = True\n')
            self.assertEqual(collect(destination, pins, base)['status'], 'passed')
            before = (run / 'source-checkout.json').read_bytes()
            build(seed, destination, run)
            self.assertEqual((run / 'source-checkout.json').read_bytes(), before)

    def test_materialized_file_and_directory_links_require_exact_effective_bytes(self):
        from source_audit import collect
        with tempfile.TemporaryDirectory() as temporary:
            root, pins, base = self.fixture(temporary, links=True)
            (root / 'alias.py').unlink()
            (root / 'alias.py').write_bytes((root / 'model.py').read_bytes())
            (root / 'shared_alias').unlink()
            (root / 'shared_alias').mkdir()
            (root / 'shared_alias/helper.py').write_bytes((root / 'shared/helper.py').read_bytes())
            report = collect(root, pins, base)
            self.assertEqual(report['status'], 'passed')
            self.assertTrue(any(r['category'] == 'materialized_symlink_content_verified'
                                for r in report['content_verified_tracked_paths']))
            # This source is not in the small recipe-hash allowlist; HEAD blob
            # validation must still detect a modification inside the copy.
            (root / 'shared_alias/helper.py').write_text('changed = True\n')
            self.assertEqual(collect(root, pins, base)['status'], 'blocked')

    def test_extra_code_inside_materialized_directory_is_rejected(self):
        from source_audit import collect
        with tempfile.TemporaryDirectory() as temporary:
            root, pins, base = self.fixture(temporary, links=True)
            (root / 'shared_alias').unlink()
            (root / 'shared_alias').mkdir()
            (root / 'shared_alias/helper.py').write_bytes((root / 'shared/helper.py').read_bytes())
            (root / 'shared_alias/extra.py').write_text('unexpected = True\n')
            self.assertEqual(collect(root, pins, base)['status'], 'blocked')

    def test_untracked_report_is_recorded_without_relaxing_tracked_source(self):
        from source_audit import collect
        with tempfile.TemporaryDirectory() as temporary:
            root, pins, base = self.fixture(temporary)
            (root / 'runtime.json').write_text('{}\n')
            report = collect(root, pins, base)
            self.assertEqual(report['status'], 'passed')
            self.assertEqual(report['permitted_non_executable_reports'][0]['path'], 'runtime.json')
            (root / 'model.py').write_text('modified_model = True\n')
            report = collect(root, pins, base)
            self.assertEqual(report['status'], 'blocked')
            self.assertIn('model.py', report['changed_tracked_paths'])
            self.assertEqual(report['source_hash_mismatches'][0]['path'], 'model.py')

    def test_untracked_source_and_report_symlink_are_rejected(self):
        from source_audit import collect
        with tempfile.TemporaryDirectory() as temporary:
            root, pins, base = self.fixture(temporary)
            (root / 'injected.py').write_text('injected = True\n')
            (root / 'report.json').symlink_to(root / 'model.py')
            report = collect(root, pins, base)
            self.assertEqual(report['status'], 'blocked')
            self.assertEqual(report['blocked_untracked_paths'], ['injected.py', 'report.json'])

    def test_wrong_sampler_bytes_are_rejected_even_with_expected_filename(self):
        from source_audit import collect, SAMPLER
        with tempfile.TemporaryDirectory() as temporary:
            root, pins, base = self.fixture(temporary)
            (root / SAMPLER).write_text('different_sampler_patch = True\n')
            report = collect(root, pins, base)
            self.assertEqual(report['changed_tracked_paths'], [SAMPLER])
            self.assertEqual(report['status'], 'blocked')
            self.assertEqual(report['source_hash_mismatches'][0]['path'], SAMPLER)


class UploadedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kaggle_only()

    def test_uploaded_extracted_and_zip_inputs_produce_same_frozen_plan(self):
        import wave
        import zipfile
        from unittest.mock import patch
        from prepare_data import prepare, verify_prepared
        from selection import prepare as freeze_selection
        # Software-only silent WAV/header and references. Never ASR evidence.
        for zipped in (False, True):
            with self.subTest(zipped=zipped), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                run = root / 'phase/runs/fixture'
                run.mkdir(parents=True)
                cfg = json.loads((SCRIPTS.parents[1] / 'configs/surt_libricss_eval/evaluation.json').read_text())
                cfg['targets'] = {'OV20': 1}
                for name, value in {'config.json': cfg, 'pins.json': {}, 'base-pins.json': {},
                                    'code-hashes.json': {}, 'data-input-settings.json': dict(
                                        declared_source='software fixture', publication='private fixture',
                                        max_zip_members=100, preparation_seconds=60)}.items():
                    (run / name).write_text(json.dumps(value))
                upload = root / 'upload'
                material = root / 'material' if zipped else upload
                recording = material / 'for_release/OV20/overlap_ratio_20.0_sil0.1_1.0_session1_actual20.5'
                (recording / 'transcription').mkdir(parents=True)
                (recording / 'record').mkdir()
                (recording / 'transcription/meeting_info.txt').write_text(
                    'start\tend\tspeaker\tutterance\ttext\n0\t8\ta\tu1\tONE TWO\n6\t15\tb\tu2\tTHREE FOUR\n')
                with wave.open(str(recording / 'record/raw_recording.wav'), 'wb') as stream:
                    stream.setnchannels(7)
                    stream.setsampwidth(2)
                    stream.setframerate(16000)
                    stream.writeframes(b'\0' * (15 * 16000 * 7 * 2))
                if zipped:
                    upload.mkdir()
                    with zipfile.ZipFile(upload / 'for_release.zip', 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
                        for path in material.rglob('*'):
                            if path.is_file():
                                bundle.write(path, 'wrapper/' + path.relative_to(material).as_posix())
                # Only mount-path admission is mocked; all planning/hash/header/
                # bounded ZIP extraction and freeze checks execute on Kaggle.
                with patch('prepare_data.mounted_path', return_value=upload.resolve()):
                    prepare(run, upload)
                    before = (run / 'prepared-input.json').read_bytes()
                    prepare(run, upload)
                    self.assertEqual((run / 'prepared-input.json').read_bytes(), before)
                binding = verify_prepared(run)
                self.assertEqual(binding['planned_samples'], 1)
                provenance = json.loads((run / 'prepared-provenance.json').read_text())
                self.assertIsNone(provenance['terms_reviewed'])
                freeze_selection(run, Path(binding['path']), Path(binding['provenance_file']), Path(binding['plan_file']))
                manifest = json.loads((run / 'manifest.json').read_text())
                self.assertEqual(len(manifest['samples']), 1)
                self.assertEqual(len(manifest['samples'][0]['segments']), 2)

    def test_zip_path_traversal_and_dev_session_are_rejected(self):
        from prepare_data import safe_member, session_info
        for name in ('../for_release/x', '/for_release/x', 'for_release/../x', 'for_release\\x'):
            with self.assertRaises(ValueError):
                safe_member(name)
        cfg = {'targets': {'OV20': 6}, 'test_sessions': list(range(1, 10))}
        self.assertIsNone(session_info('for_release/OV20/overlap_ratio_20.0_sil0.1_1.0_session0_actual20.5/transcription/meeting_info.txt', cfg))


class AssetAcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kaggle_only()

    def test_data_absence_is_distinct_from_missing_provenance(self):
        from inputs import discover_data
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            matches, report = discover_data(root)
            self.assertEqual(matches, [])
            self.assertEqual(report['category'], 'LIBRICSS_AUDIO_NOT_FOUND')
            (root / 'raw_recording.wav').write_bytes(b'filename-only fixture; not audio')
            _, report = discover_data(root)
            self.assertEqual(report['category'], 'LIBRICSS_PROVENANCE_MISSING')

    def test_data_ambiguity_lists_actual_eligible_roots(self):
        from inputs import discover_data
        from selection import OFFICIAL
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('one', 'two'):
                (root / name / 'for_release').mkdir(parents=True)
                (root / name / 'provenance.json').write_text(json.dumps(dict(official_drive_file_id=OFFICIAL)))
            matches, report = discover_data(root)
            self.assertEqual(len(matches), 2)
            self.assertEqual(report['category'], 'MULTIPLE_LIBRICSS_INPUTS')
            self.assertEqual(len(report['eligible_roots']), 2)

    def test_failed_transfer_reservation_survives_reopen(self):
        from download_model import reserve
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'ledger.jsonl'
            with path.open('x+') as stream:
                self.assertEqual(reserve(stream, 'fixture', 6, 10), 6)
            # Simulated request failure: no completion, but its charge persists.
            original = path.read_bytes()
            with path.open('a+') as stream:
                with self.assertRaises(RuntimeError):
                    reserve(stream, 'retry', 6, 10)
            self.assertEqual(path.read_bytes(), original)

    def test_corrupt_weight_ledger_is_not_reset(self):
        from download_model import reserve
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'ledger.jsonl'
            with path.open('x+') as stream:
                reserve(stream, 'fixture', 6, 20)
            record = json.loads(path.read_text())
            record['reserved_payload_bytes'] = 0
            path.write_text(json.dumps(record) + '\n')
            with path.open('a+') as stream:
                with self.assertRaises(RuntimeError):
                    reserve(stream, 'retry', 6, 20)


class PackagingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kaggle_only()

    def test_repeated_input_blocker_preserves_first_and_records_retries(self):
        from inputs import record_blocker, record_input
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            blocker = root / 'asset-blocker.json'
            first = record_blocker(blocker, dict(status='missing'))
            original = blocker.read_bytes()
            second = record_blocker(blocker, dict(status='hash_mismatch'))
            self.assertNotEqual(first, second)
            self.assertEqual(blocker.read_bytes(), original)
            self.assertEqual(json.loads(second.read_text())['status'], 'hash_mismatch')
            binding = root / 'assets.json'
            record_input(binding, dict(path='same'))
            record_input(binding, dict(path='same'))
            with self.assertRaises(SystemExit):
                record_input(binding, dict(path='different'))
            self.assertEqual(json.loads(binding.read_text()), dict(path='same'))

    def test_listening_contains_audio_review_excludes_private(self):
        from pipeline import archive
        # Deliberately non-audio software bytes: packaging test, no ASR claim.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'phase'
            run = root / 'runs/fixture'
            sample = run / 'samples/sample-000'
            sample.mkdir(parents=True)
            (root / 'cache').mkdir()
            cfg = json.loads((SCRIPTS.parents[1] / 'configs/surt_libricss_eval/evaluation.json').read_text())
            (run / 'config.json').write_text(json.dumps(cfg))
            (sample / 'input.wav').write_bytes(b'packaging-software-fixture')
            (sample / 'reference.txt').write_text('PRIVATE TEST TEXT')
            (run / 'logs').mkdir()
            (run / 'logs/private.log').write_text('PRIVATE TEST TEXT')
            archive(run)
            listing = next((root / 'archives').glob('*listening*tar.gz'))
            review = next((root / 'archives').glob('*review*tar.gz'))
            with tarfile.open(listing) as bundle:
                self.assertIn('samples/sample-000/input.wav', bundle.getnames())
                self.assertIn('samples/sample-000/reference.txt', bundle.getnames())
            with tarfile.open(review) as bundle:
                self.assertFalse(any('samples/' in p or 'logs/' in p for p in bundle.getnames()))


if __name__ == '__main__':
    unittest.main()
