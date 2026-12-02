"""Kaggle-only bounded acquisition tests with fake HTTP; no real corpus/audio."""
import io
import hashlib
from pathlib import Path
import platform
import sys
import tempfile
import unittest

if platform.system() != 'Linux' or not Path('/kaggle/working').is_dir():
    raise RuntimeError('These tests are authorized only on Kaggle')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/surt_pilot'))
from acquire import AcquisitionStop, CacheBoundary, RangeReader, metadata_snapshot
from pipeline import CONFIG, grouped_splits, read


class AcquisitionTests(unittest.TestCase):
    class Raw(io.BytesIO):
        def read(self, size=-1, decode_content=False):
            return super().read(size)

    class Response:
        def __init__(self, status=206, content_range='bytes 0-3/16', body=b'abcd'):
            self.status_code = status
            self.headers = {'Content-Range': content_range, 'Content-Length': str(len(body))}
            self.raw = AcquisitionTests.Raw(body)
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

    class Session:
        def __init__(self, response):
            self.response = response
            self.calls = []

        def get(self, url, **kwargs):
            self.calls.append(kwargs)
            return self.response

        def close(self):
            pass

    def reader(self, directory, response, cache_only=False):
        session = self.Session(response)
        settings = dict(prior_archive_body_bytes_minimum=0, range_block_bytes=4,
                        metadata_prefix_bytes=8, archive_transport_cap_bytes=16)
        evidence = dict(archive_size_bytes=16, archive_sha256_reported_by_api='a' * 64)
        reader = RangeReader(Path(directory), settings, evidence, 'unit-key', {}, session=session, cache_only=cache_only)
        reader.url = 'https://example.invalid/ephemeral'
        return reader, session

    def test_range_status_checked_before_body_and_charge_survives_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            response = self.Response(status=200, body=b'overlarge body')
            reader, session = self.reader(temp, response)
            with self.assertRaises(AcquisitionStop):
                reader.read(4)
            self.assertEqual(response.raw.tell(), 0)
            self.assertEqual(reader.charged(), 4)
            self.assertTrue(response.closed)
            self.assertTrue(session.calls[0]['stream'])
            self.assertFalse(session.calls[0]['allow_redirects'])
            self.assertNotIn('Authorization', session.calls[0]['headers'])

    def test_full_content_range_checked_not_only_start(self):
        with tempfile.TemporaryDirectory() as temp:
            reader, session = self.reader(temp, self.Response(content_range='bytes 0-3/99'))
            with self.assertRaises(AcquisitionStop):
                reader.read(4)
            self.assertEqual(reader.network_bytes, 0)

    def test_cache_replay_does_not_reset_ledger_or_request_network(self):
        with tempfile.TemporaryDirectory() as temp:
            reader, session = self.reader(temp, self.Response())
            self.assertEqual(reader.read(4), b'abcd')
            self.assertEqual(reader.charged(), 4)
            replay, replay_session = self.reader(temp, self.Response())
            self.assertEqual(replay.read(4), b'abcd')
            self.assertEqual(replay_session.calls, [])
            self.assertEqual(replay.charged(), 4)
            self.assertEqual(replay.network_bytes, 0)
            self.assertEqual(replay.cached_bytes, 4)

    def test_cache_corruption_stops_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            reader, _ = self.reader(temp, self.Response())
            reader.read(4)
            target = next(Path(temp).rglob('000000000000-4.bin'))
            target.write_bytes(b'bad!')
            replay, session = self.reader(temp, self.Response())
            with self.assertRaises(AcquisitionStop):
                replay.read(4)
            self.assertEqual(session.calls, [])
            self.assertEqual(target.read_bytes(), b'bad!')

    def test_cache_only_boundary_never_requests_or_reserves_more_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            original, _ = self.reader(temp, self.Response())
            original.read(4)
            ledger = (Path(temp) / 'ledger.jsonl').read_bytes()
            cached, session = self.reader(temp, self.Response(), cache_only=True)
            self.assertEqual(cached.read(4), b'abcd')
            with self.assertRaises(CacheBoundary):
                cached.read(4)
            self.assertEqual(session.calls, [])
            self.assertEqual(cached.network_bytes, 0)
            self.assertEqual(cached.asset_requests, 0)
            self.assertEqual((Path(temp) / 'ledger.jsonl').read_bytes(), ledger)

    def test_cache_only_does_not_initialize_a_missing_transfer_ledger(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(AcquisitionStop):
                self.reader(temp, self.Response(), cache_only=True)
            self.assertFalse((Path(temp) / 'ledger.jsonl').exists())

    def test_retained_tsv_and_conversion_are_bounded(self):
        config = read(CONFIG)
        with tempfile.TemporaryDirectory() as temp:
            source = io.BytesIO('client_id\tpath\tsentence\tlocale\ns1\ta.mp3\tسلام\tfa\n'.encode())
            result, consumed, columns = metadata_snapshot(source, config, Path(temp) / 'metadata.jsonl')
            self.assertEqual(len(result), 1)
            self.assertIsNone(result[0]['duration_metadata_seconds'])
            self.assertEqual(result[0]['sentence'], 'سلام')
            config['limits']['metadata_bytes'] = 20
            with self.assertRaises(AcquisitionStop):
                metadata_snapshot(io.BytesIO('client_id\tpath\tsentence\tlocale\ns1\tb.mp3\tسلام\tfa\n'.encode()), config,
                                  Path(temp) / 'too-small.jsonl')

    def test_sampling_includes_speakers_after_first_5000_source_rows(self):
        config = read(CONFIG)
        header = 'client_id\tpath\tsentence\tlocale\n'
        early = [f's0\ta{i}.mp3\tواژه\tfa\n' for i in range(5000)]
        late = [f's{s}\tb{s}-{i}.mp3\tواژه\tfa\n' for s in range(1, 8) for i in range(2)]
        payload = (header + ''.join(early + late)).encode()
        with tempfile.TemporaryDirectory() as temp:
            stats = {}
            result, consumed, _ = metadata_snapshot(io.BytesIO(payload), config,
                Path(temp) / 'metadata.jsonl', diagnostics=stats, expected_size=len(payload))
            self.assertTrue(stats['metadata_source_complete'])
            self.assertEqual(stats['metadata_source_rows_scanned'], 5014)
            self.assertEqual(stats['metadata_source_speakers_seen'], 8)
            self.assertEqual(stats['metadata_source_sha256'], hashlib.sha256(payload).hexdigest())
            self.assertEqual(consumed, len(payload))
            self.assertEqual(len({r['client_id'] for r in result}), 8)
            self.assertTrue(any(r['source_tsv_row'] >= 5000 for r in result))
            self.assertLessEqual(sum(r['client_id'] == 's0' for r in result), config['limits']['clips_per_speaker'])

    def test_cache_availability_precedes_speaker_sampling_without_changing_source_hash(self):
        config = read(CONFIG)
        config['limits']['speakers'] = 1
        payload = ('client_id\tpath\tsentence\tlocale\n' + ''.join(
            f's{i}\tc{i}.mp3\tسلام\tfa\n' for i in range(8))).encode()
        with tempfile.TemporaryDirectory() as temp:
            original, _, _ = metadata_snapshot(io.BytesIO(payload), config,
                Path(temp) / 'original.jsonl', expected_size=len(payload))
            excluded = original[0]['path']
            eligible = {f'c{i}.mp3' for i in range(8)} - {excluded}
            joined = Path(temp) / 'joined'
            joined.mkdir()
            stats = {}
            result, _, _ = metadata_snapshot(io.BytesIO(payload), config,
                joined / 'metadata.jsonl', diagnostics=stats, expected_size=len(payload),
                eligible_paths=eligible)
            self.assertEqual(len(result), 1)
            self.assertIn(result[0]['path'], eligible)
            self.assertEqual(stats['metadata_source_rows_scanned'], 8)
            self.assertEqual(stats['metadata_source_speakers_seen'], 8)
            self.assertEqual(stats['metadata_source_sha256'], hashlib.sha256(payload).hexdigest())

    def test_literal_and_unmatched_quotes_do_not_consume_tsv_columns(self):
        config = read(CONFIG)
        references = ['"سلام به دنیا', 'او گفت "سلام"']
        payload = ('client_id\tpath\tsentence\tlocale\n' + ''.join(
            f's{i}\tquote{i}.mp3\t{text}\tfa\n' for i, text in enumerate(references))).encode()
        with tempfile.TemporaryDirectory() as temp:
            result, _, _ = metadata_snapshot(io.BytesIO(payload), config,
                Path(temp) / 'metadata.jsonl', expected_size=len(payload))
            self.assertEqual({row['sentence'] for row in result}, set(references))
            self.assertTrue(all(row['locale'] == 'fa' for row in result))

    def test_real_column_mismatch_still_stops_without_silently_skipping(self):
        config = read(CONFIG)
        payload = b'client_id\tpath\tsentence\tlocale\ns1\ta.mp3\tmissing-locale\n'
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'metadata.jsonl'
            with self.assertRaisesRegex(AcquisitionStop, r'data row 0 .*expected 4, got 3'):
                metadata_snapshot(io.BytesIO(payload), config, target, expected_size=len(payload))
            self.assertFalse(target.exists())

    def test_selected_identities_do_not_depend_on_source_row_order(self):
        config = read(CONFIG)
        header = 'client_id\tpath\tsentence\tlocale\n'
        records = [f's{s}\tc{s}-{i}.mp3\tواژه\tfa\n' for s in range(8) for i in range(12)]
        config['limits']['speakers'] = 6
        with tempfile.TemporaryDirectory() as temp:
            left = Path(temp) / 'left'
            right = Path(temp) / 'right'
            left.mkdir()
            right.mkdir()
            first, _, _ = metadata_snapshot(io.BytesIO((header + ''.join(records)).encode()), config, left / 'metadata.jsonl')
            second, _, _ = metadata_snapshot(io.BytesIO((header + ''.join(reversed(records))).encode()), config, right / 'metadata.jsonl')
            self.assertEqual({(r['client_id'], r['path']) for r in first},
                             {(r['client_id'], r['path']) for r in second})
            self.assertEqual(len({r['client_id'] for r in first}), 6)

    def test_source_scan_stops_at_caps_without_persisting_a_partial_sample(self):
        config = read(CONFIG)
        payload = b'client_id\tpath\tsentence\tlocale\ns1\ta.mp3\tx\tfa\ns2\tb.mp3\ty\tfa\n'
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'metadata.jsonl'
            config['prefix_inspection']['metadata_source_bytes'] = 16
            source = io.BytesIO(payload)
            with self.assertRaises(AcquisitionStop):
                metadata_snapshot(source, config, target, expected_size=len(payload))
            self.assertEqual(source.tell(), 0)
            self.assertFalse(target.exists())
            config['prefix_inspection']['metadata_source_bytes'] = 1024
            config['prefix_inspection']['metadata_source_rows'] = 1
            stats = {}
            with self.assertRaises(AcquisitionStop):
                metadata_snapshot(io.BytesIO(payload), config, target, diagnostics=stats, expected_size=len(payload))
            self.assertFalse(stats['metadata_source_complete'])
            self.assertEqual(stats['metadata_source_rows_scanned'], 1)
            self.assertFalse(target.exists())

    def test_seeded_groups_require_two_speakers_per_split_without_seed_search(self):
        config = read(CONFIG)
        candidates = [dict(speaker_hash=str(i), prior_model_exposure=False) for i in range(6)]
        assignment = grouped_splits(candidates, config)
        self.assertEqual(assignment, grouped_splits(list(reversed(candidates)), config))
        self.assertEqual(set(assignment.values()), {'train', 'validation', 'test'})
        candidates[0]['prior_model_exposure'] = True
        self.assertEqual(grouped_splits(candidates, config)['0'], 'train')
        with self.assertRaises(ValueError):
            grouped_splits(candidates[:4], config)


if __name__ == '__main__':
    unittest.main()
