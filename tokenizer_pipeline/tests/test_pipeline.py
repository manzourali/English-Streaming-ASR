"""Normalizer regressions, bounded acquisition checks, and offline artifact smoke test."""
import gzip
import hashlib
import io
import json
import random
import sys
import tarfile
import tempfile
import unittest
import zipfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from common import ALPHABET, MODEL, RECEIPT, TRANSCRIPTS, PipelineError, config, sha256, write_json, write_text
from download_metadata import RangePrefix, extract_metadata, extract_sentences
from normalize_transcripts import normalize_rows, normalize_text, prepare_corpus
from package_tokenizer import package
from train_tokenizer import train
from validate_tokenizer import EXAMPLES


class NormalizationTests(unittest.TestCase):
    def test_letters(self):
        self.assertEqual(normalize_text("علي كتاب"), "علی کتاب")

    def test_zwnj(self):
        self.assertEqual(normalize_text("می‌روم کتاب‌ها"), "می‌روم کتاب‌ها")

    def test_nfc(self):
        self.assertEqual(normalize_text("ا\u0653باد"), "آباد")

    def test_whitespace(self):
        self.assertEqual(normalize_text("  من\t امروز\nرفتم\u00a0 "), "من امروز رفتم")

    def test_punctuation_and_numerals(self):
        self.assertEqual(normalize_text("سلام، حالت خوب است؟ بله؛ ۱۲۳."), "سلام، حالت خوب است؟ بله؛ ۱۲۳.")

    def test_empty_duplicate_and_script_counts(self):
        rows = [" \t", "يك", "یک", "Latin", "مدل SURT"]
        corpus, stats = normalize_rows(rows, keep_mixed_script=False)
        self.assertEqual(corpus, ["یک"])
        self.assertEqual(stats["original_records"], 5)
        self.assertEqual(stats["filtered_records_by_reason"],
                         dict(empty=1, duplicate=1, mixed_script=1, non_persian=1, reserved_or_control=0))
        self.assertEqual(stats["mixed_script_records"], 1)


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.dataset = config()["dataset"]
        self.tsv = 'client_id\tpath\tsentence_id\tsentence\tlocale\nx\tx.mp3\t1\t"کتاب\tfa\n'.encode()
        self.dataset.update(member_bytes=len(self.tsv), member_sha256=hashlib.sha256(self.tsv).hexdigest(),
                            expected_records=1)

    def test_extract_sentence_preserves_literal_quote(self):
        headers, rows = extract_sentences(self.tsv, self.dataset)
        self.assertIn("sentence", headers)
        self.assertEqual(rows, ['"کتاب'])

    def test_reject_invalid_utf8(self):
        with self.assertRaisesRegex(PipelineError, "UTF-8"):
            extract_sentences(self.tsv + b"\xff", self.dataset)

    def test_stop_at_audio_before_target(self):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w") as archive:
            archive.addfile(tarfile.TarInfo("fa/clips/a.mp3"))
        with self.assertRaisesRegex(PipelineError, "audio member"):
            extract_metadata(io.BytesIO(gzip.compress(stream.getvalue())), self.dataset, 65536)

    def test_complete_metadata_prefix_through_bounded_ranges(self):
        stream = io.BytesIO()
        member = tarfile.TarInfo(f"{self.dataset['release']}/fa/train.tsv")
        member.size = len(self.tsv)
        with tarfile.open(fileobj=stream, mode="w") as archive:
            archive.addfile(member, io.BytesIO(self.tsv))
        payload = gzip.compress(stream.getvalue()).ljust(4096, b"\0")
        session = Mock()

        def request(_method, _url, *, headers, **options):
            start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
            self.assertFalse(options["allow_redirects"])
            response = Mock(status_code=206, headers={"Content-Range": f"bytes {start}-{end}/4096",
                                                       "Content-Length": str(end - start + 1)})
            response.iter_content.return_value = [payload[start:end + 1]]
            return nullcontext(response)

        session.request.side_effect = request
        prefix = RangePrefix(session, "https://example.test/file", len(payload),
                             {"range_bytes": 64, "max_reserved_bytes": 2048}, Mock())
        self.assertEqual(extract_metadata(prefix, self.dataset, 65536), self.tsv)
        self.assertLess(prefix.received, len(payload))
        self.assertEqual(prefix.reserved, prefix.received)

    def test_never_reads_full_response(self):
        response = Mock(status_code=200)
        session = Mock()
        session.request.return_value = nullcontext(response)
        prefix = RangePrefix(session, "https://example.test/file", 4096,
                             {"range_bytes": 64, "max_reserved_bytes": 128}, Mock())
        with self.assertRaisesRegex(PipelineError, "HTTP 200"):
            prefix.read(64)
        response.iter_content.assert_not_called()

    @patch("download_metadata.time.sleep")
    def test_transient_retry_reserves_bytes_again(self, sleep):
        session = Mock()
        session.request.side_effect = [
            nullcontext(Mock(status_code=429, headers={"Retry-After": "3"})),
            nullcontext(Mock(status_code=206, headers={"Content-Range": "bytes 0-63/4096",
                                                        "Content-Length": "64"},
                             iter_content=Mock(return_value=[b"x" * 64]))),
        ]
        prefix = RangePrefix(session, "https://example.test/file", 4096,
                             {"range_bytes": 64, "max_reserved_bytes": 128}, Mock())
        self.assertEqual(prefix.read(64), b"x" * 64)
        self.assertEqual(prefix.reserved, 128)
        sleep.assert_called_once_with(3)
        with self.assertRaisesRegex(PipelineError, "prefix limit"):
            prefix.read(64)


class ArtifactSmokeTest(unittest.TestCase):
    def test_training_validation_and_portable_zip(self):
        rng = random.Random(31)
        rows = list(EXAMPLES.values())
        rows.extend("متن " + "".join(rng.choices(ALPHABET, k=8)) for _ in range(1200))
        log = Mock()
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "persian-surt-tokenizer"
            write_text(out / TRANSCRIPTS, "".join(json.dumps(row) + "\n" for row in rows))
            write_json(out / RECEIPT, {"status": "success", "dataset": config()["dataset"],
                                       "records": len(rows), "transcripts_sha256": sha256(out / TRANSCRIPTS)})
            self.assertEqual(prepare_corpus(out, log), len(rows))
            train(out, log)
            first_hash = sha256(out / MODEL)
            train(out, log)
            self.assertEqual(sha256(out / MODEL), first_hash)
            package(out, log)
            report = json.loads((out / "reports/tokenizer_report.json").read_text())
            self.assertTrue(report["passed"])
            self.assertEqual(report["vocab_size"], 500)
            self.assertEqual(report["alphabet_covered"], 32)
            with zipfile.ZipFile(out.with_suffix(".zip")) as archive:
                self.assertIsNone(archive.testzip())
                self.assertFalse(any("normalized.txt" in path or ".work" in path for path in archive.namelist()))


if __name__ == "__main__":
    unittest.main()
