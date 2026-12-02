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


class AssetAcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kaggle_only()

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
