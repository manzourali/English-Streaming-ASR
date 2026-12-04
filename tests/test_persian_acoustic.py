"""New contract tests. Kaggle only; fixtures are not real-data smoke evidence."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from streaming_asr.simulation.contracts import normalize_for_alignment, overlap_metrics, validate_words

pytestmark = pytest.mark.skipif(not Path("/kaggle/working").is_dir(), reason="Project execution policy: Kaggle only")


def test_normalization_keeps_original_spans_and_zwnj_word_identity():
    original = "  مي‌روم، كجا؟  "
    value = normalize_for_alignment(original)
    assert value["original"] == original
    assert value["normalized"] == "میروم کجا"
    assert len(value["words"]) == 2
    for word in value["words"]:
        assert original[word["original_start"]:word["original_end"]] == word["original"]


def test_overlap_unions_each_speaker_and_uses_half_open_intervals():
    result = overlap_metrics({"a": [(0, 3), (2, 4)], "b": [(2, 5)]}, 6)
    assert result["overlap_seconds"] == 2
    assert result["speaker_activity_seconds"] == 7
    assert result["overlap_timeline_ratio"] == pytest.approx(2 / 6)
    assert result["overlap_to_speaker_activity_ratio"] == pytest.approx(2 / 7)
    assert result["overlapping_speaker_seconds_ratio"] == pytest.approx(4 / 7)
    touching = overlap_metrics({"a": [(0, 2)], "b": [(2, 3)]}, 4)
    assert touching["overlap_seconds"] == 0


@pytest.mark.parametrize("interval", [(-1, 1), (2, 1), (0, float("nan")), (0, 9)])
def test_bad_activity_cannot_silently_change_overlap(interval):
    with pytest.raises(ValueError):
        overlap_metrics({"a": [interval], "b": [(1, 2)]}, 3)


@pytest.mark.parametrize("words", [
    [dict(word="سلام", start=0, end=1, score=1)],  # missing second word
    [dict(word="سلام", start=0, end=2, score=1), dict(word="دنیا", start=1, end=3, score=1)],
    [dict(word="سلام", start=0, end=1, score=.01), dict(word="دنیا", start=1, end=2, score=1)],
    [dict(word="سلام", start=0, end=1, score=1), dict(word="دنیا", start=1, end=4, score=1)],
])
def test_partial_nonmonotonic_low_confidence_or_out_of_bounds_alignment_rejected(words):
    with pytest.raises(ValueError):
        validate_words(words, "سلام دنیا", 3, min_score=.15)


def test_valid_alignment_preserves_gaps_without_uniform_timestamps():
    words = [dict(word="سلام", start=.2, end=.5, score=.9),
             dict(word="دنیا", start=1.5, end=2.8, score=.8)]
    validate_words(words, "سلام دنیا", 3, min_score=.15)


def test_empty_alignment_is_not_full_coverage():
    with pytest.raises(ValueError):
        validate_words([], "", 3)


def test_production_approval_is_bound_to_all_five_sealed_gates(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts/persian_acoustic"
    spec = importlib.util.spec_from_file_location("pa_test_common", scripts / "common.py")
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    monkeypatch.setitem(sys.modules, "common", common)
    spec = importlib.util.spec_from_file_location("pa_test_generate", scripts / "generate.py")
    generate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generate)
    evidence = tmp_path / "smoke.json"
    evidence.write_text('{"observed":true}')
    gates = tmp_path / "five-gates.json"
    common.write(gates, dict(all_passed=True, files={"smoke.json": common.sha256(evidence)}))
    approval = tmp_path / "review.json"
    value = dict(decision="approve-four-hour-generation", run=str(tmp_path.resolve()),
                 reviewer="user", reviewed_at="2026-12-04", five_gates_sha256=common.sha256(gates))
    approval.write_text(json.dumps(value))
    assert generate.require_approval(tmp_path, approval) == value
    evidence.write_text('{"observed":false}')
    with pytest.raises(RuntimeError, match="Sealed artifact"):
        generate.require_approval(tmp_path, approval)
    evidence.write_text('{"observed":true}')
    value["five_gates_sha256"] = "0" * 64
    approval.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Explicit user review"):
        generate.require_approval(tmp_path, approval)
