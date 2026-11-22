"""Kaggle-only bounded acquisition tests with fake HTTP; no real corpus/audio."""
import io
import json
from pathlib import Path
import platform
import sys
import tempfile
import unittest

if platform.system() != 'Linux' or not Path('/kaggle/working').is_dir():
    raise RuntimeError('These tests are authorized only on Kaggle')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/surt_pilot'))
from acquire import AcquisitionStop, RangeReader, metadata_snapshot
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

    def reader(self, directory, response):
        session = self.Session(response)
        settings = dict(prior_archive_body_bytes_minimum=0, range_block_bytes=4,
                        metadata_prefix_bytes=8, archive_transport_cap_bytes=16)
        evidence = dict(archive_size_bytes=16, archive_sha256_reported_by_api='a' * 64)
        reader = RangeReader(Path(directory), settings, evidence, 'unit-key', {}, session=session)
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
                metadata_snapshot(io.BytesIO(b'client_id\tpath\tsentence\tlocale\n'), config,
                                  Path(temp) / 'too-small.jsonl')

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
