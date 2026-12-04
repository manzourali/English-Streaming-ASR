"""New contract tests. Kaggle only; fixtures are not real-data smoke evidence."""
import importlib.util
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

from streaming_asr.simulation.contracts import normalize_for_alignment, overlap_metrics, validate_words
from streaming_asr.simulation.segments import word_segment_plan
from streaming_asr.simulation.amplitude import overflow_attenuation

pytestmark = pytest.mark.skipif(not Path("/kaggle/working").is_dir(), reason="Project execution policy: Kaggle only")


def test_common_overflow_attenuation_preserves_admissible_gain_and_all_ratios():
    assert overflow_attenuation({"mix": .999, "reference": .8}) == 1
    peaks = {"mix": 1.034026027, "reference1": .7, "reference2": .6}
    attenuation = overflow_attenuation(peaks)
    assert peaks["mix"] * attenuation == pytest.approx(.99)
    assert all(0 < p * attenuation < 1 for p in peaks.values())
    assert peaks["reference1"] * attenuation / (peaks["reference2"] * attenuation) == pytest.approx(.7 / .6)
    # A reference, not the mixture, can be the limiting stream.
    assert overflow_attenuation({"mix": .8, "reference": 1.2}) == pytest.approx(.99 / 1.2)


@pytest.mark.parametrize("peak", [0, -1, float("nan"), float("inf")])
def test_gain_policy_never_masks_silence_or_nonfinite_output(peak):
    with pytest.raises(ValueError, match="Silent/nonfinite"):
        overflow_attenuation({"mix": peak})


@pytest.mark.parametrize("tamper", [False, True])
def test_production_recovery_preserves_only_sealed_completed_prefix(tmp_path, monkeypatch, tamper):
    scripts = Path(__file__).resolve().parents[1] / "scripts/persian_acoustic"
    modules = {}
    for name in ("common", "generate", "inherit"):
        spec = importlib.util.spec_from_file_location(f"pa_prod_{name}", scripts / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setitem(sys.modules, name, module)
        modules[name] = module
    common, generate, recovery = (modules[n] for n in ("common", "generate", "inherit"))
    cfg = dict(seed=7, meeting_seconds=60, full_mixture_seconds=120, overlap_targets=[.1, .4])
    plan = generate.production_plan(cfg)
    root = tmp_path / "production"
    first = root / "meeting-0000/attempt-1"
    first.mkdir(parents=True)
    common.write(root / "plan.json", plan)
    audio = first / "input.wav"
    audio.write_bytes(b"integrity-fixture-not-audio")
    profile = dict(boost=5, hmm_params=dict(beta_ir=1.5))
    calibration = dict(targets={str(t): profile for t in cfg["overlap_targets"]})
    common.write(first / "meeting.json", dict(seed=10007, target_overlap=plan["targets"][0],
                 config=dict(duration=60, boost_overlap_factor=5, hmm_params=profile["hmm_params"]),
                 actual_overlap=dict(mixture_seconds=60), files=common.seal(first, [audio])))
    incomplete = root / "meeting-0001/attempt-2"
    incomplete.mkdir(parents=True)
    (incomplete / "input.wav").write_bytes(b"failed-attempt-must-stay-out")
    if tamper:
        audio.write_bytes(b"changed")
        with pytest.raises(RuntimeError, match="Sealed artifact changed"):
            recovery.completed_production_files(tmp_path, cfg, calibration)
    else:
        paths, receipt = recovery.completed_production_files(tmp_path, cfg, calibration)
        assert len(receipt["completed"]) == 1
        assert set(paths) == {"production/meeting-0000/attempt-1/input.wav",
                              "production/meeting-0000/attempt-1/meeting.json"}
        assert (incomplete / "input.wav").read_bytes() == b"failed-attempt-must-stay-out"


def test_word_segments_preserve_order_all_words_and_internal_pauses():
    words = [dict(word=str(i), start=s, end=e) for i, (s, e) in enumerate(
        [(.2, .5), (.6, .9), (1., 1.3), (1.4, 1.7)])]
    original = deepcopy(words)
    plan = word_segment_plan(words, 2, 1.5, .05)
    assert [(p["first_word"], p["stop_word"]) for p in plan] == [(0, 3), (3, 4)]
    assert [i for p in plan for i in range(p["first_word"], p["stop_word"])] == list(range(4))
    for view in plan:
        assert view["start"] <= words[view["first_word"]]["start"]
        assert view["end"] >= words[view["stop_word"] - 1]["end"]
        assert view["end"] - view["start"] <= 1.5 + 1 / 16000
    assert words == original


def test_long_single_word_is_not_cut_to_force_turn_duration():
    plan = word_segment_plan([dict(word="long", start=.3, end=2.4)], 3, 1.5, .05)
    assert len(plan) == 1 and plan[0]["exceeds_target"]
    assert plan[0]["start"] <= .3 and plan[0]["end"] >= 2.4


def test_calibration_recovery_only_allows_append_and_preserves_input_configs(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts/persian_acoustic"
    spec = importlib.util.spec_from_file_location("pa_inherit_common", scripts / "common.py")
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    monkeypatch.setitem(sys.modules, "common", common)
    spec = importlib.util.spec_from_file_location("pa_inherit", scripts / "inherit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parent = dict(generation=dict(speech_padding_seconds=.05), seed=7,
                  calibration=dict(seconds=60, max_target_error=.08, profiles=[dict(boost=5)]))
    child = deepcopy(parent)
    child["calibration"]["profiles"].append(dict(boost=100))
    original = deepcopy(parent)
    profiles, settings = module.calibration_extension(parent, child)
    assert profiles == parent["calibration"]["profiles"]
    assert settings == dict(seconds=60, max_target_error=.08)
    assert parent == original
    cases = []
    for section, key, value in [("generation", "speech_padding_seconds", 0),
                                 ("calibration", "seconds", 20),
                                 ("calibration", "max_target_error", .2)]:
        changed = deepcopy(child)
        changed[section][key] = value
        cases.append(changed)
    modified = deepcopy(child)
    modified["calibration"]["profiles"][0]["boost"] = 20
    cases.extend([modified, original])
    for changed in cases:
        with pytest.raises(ValueError, match="only appending"):
            module.calibration_extension(parent, changed)
    segmented = deepcopy(parent)
    segmented["generation"]["maximum_segment_seconds"] = 1.5
    module.prepared_extension(parent, segmented)
    with pytest.raises(ValueError, match="only appending"):
        module.calibration_extension(parent, segmented)
    changed = deepcopy(segmented)
    changed["calibration"]["max_target_error"] = .2
    with pytest.raises(ValueError, match="only changing word segmentation"):
        module.prepared_extension(parent, changed)
    gain_child = deepcopy(parent)
    parent["audio"] = dict(loudness_lufs=-23)
    gain_child["audio"] = dict(loudness_lufs=-23, overflow_peak_target=.99,
                               overflow_policy="reduce-common-gain-only-on-overflow")
    module.production_extension(parent, gain_child)
    gain_child["seed"] += 1
    with pytest.raises(ValueError, match="only the common overflow"):
        module.production_extension(parent, gain_child)


@pytest.mark.parametrize("tamper", [False, True])
def test_reused_calibration_skips_old_simulation_and_checks_seals(tmp_path, monkeypatch, tamper):
    scripts = Path(__file__).resolve().parents[1] / "scripts/persian_acoustic"
    spec = importlib.util.spec_from_file_location("pa_reuse_common", scripts / "common.py")
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    monkeypatch.setitem(sys.modules, "common", common)
    spec = importlib.util.spec_from_file_location("pa_reuse_generate", scripts / "generate.py")
    generate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generate)
    profiles = [dict(boost=b, hmm_params=dict(beta_ir=1)) for b in (5, 100)]
    config = dict(seed=123, meeting_seconds=60, overlap_targets=[.1, .4], generation={},
                  calibration=dict(seconds=60, samples_per_factor=1, profiles=profiles, max_target_error=.08))
    common.write(tmp_path / "config.json", config)
    folder = tmp_path / "calibration/profile-0-0"
    folder.mkdir(parents=True)
    old = folder / "meeting.json"
    common.write(old, dict(actual_overlap=dict(overlap_timeline_ratio=.1, overlap_seconds=6, mixture_seconds=60), files={}))
    common.write(tmp_path / "calibration-reuse.json",
                 dict(profiles=profiles[:1], files=common.seal(tmp_path, [old])))
    common.write(tmp_path / "inheritance-completed.json", dict(files=common.seal(tmp_path, [old, tmp_path / "calibration-reuse.json"])))
    if tamper:
        old.write_text("{}")
    monkeypatch.setattr(generate, "stage", lambda *a: nullcontext(True))
    monkeypatch.setattr(generate, "sources", lambda *a: ([], []))
    monkeypatch.setattr(generate, "budget", lambda *a: None)
    calls = []

    def fake_simulate(cuts, rows, destination, **kwargs):
        calls.append(kwargs)
        ratio = .1 if kwargs["boost_overlap_factor"] == 5 else .4
        return dict(actual_overlap=dict(overlap_timeline_ratio=ratio, overlap_seconds=60 * ratio, mixture_seconds=60))

    monkeypatch.setattr(generate, "simulate", fake_simulate)
    monkeypatch.setattr(generate, "complete", lambda *a: None)
    if tamper:
        with pytest.raises(RuntimeError, match="Sealed artifact changed"):
            generate.calibration(tmp_path)
        assert calls == []
    else:
        generate.calibration(tmp_path)
        assert [c["seed"] for c in calls] == [123, 1123, 1124]
        assert calls[0]["boost_overlap_factor"] == 100
        assert common.read(tmp_path / "calibration/report.json")["reused_profiles"] == 1


@pytest.mark.parametrize("overlaps", [[0, 0.4], [0, 0, 0, 0]])
def test_smoke_search_is_bounded_and_preserves_zero_overlap_candidates(tmp_path, monkeypatch, overlaps):
    scripts = Path(__file__).resolve().parents[1] / "scripts/persian_acoustic"
    spec = importlib.util.spec_from_file_location("pa_smoke_common", scripts / "common.py")
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    monkeypatch.setitem(sys.modules, "common", common)
    spec = importlib.util.spec_from_file_location("pa_smoke_generate", scripts / "generate.py")
    generate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generate)
    config = dict(seed=123, smoke_seconds=20,
                  smoke_search=dict(maximum_attempts=4, boost_factors=[1.5, 5.0]))
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(generate, "stage", lambda *a: nullcontext(True))
    monkeypatch.setattr(generate, "sources", lambda *a: ([], []))
    monkeypatch.setattr(generate, "budget", lambda *a: None)
    calls, completed = [], []

    def fake_simulate(cuts, rows, destination, **kwargs):
        destination.mkdir()
        receipt = dict(seed=kwargs["seed"], actual_overlap=dict(overlap_seconds=overlaps[len(calls)]))
        calls.append(kwargs)
        common.write(destination / "meeting.json", receipt)
        return receipt

    monkeypatch.setattr(generate, "simulate", fake_simulate)
    monkeypatch.setattr(generate, "complete", lambda *a: completed.append(a))
    if any(overlaps):
        generate.smoke(tmp_path)
        assert len(completed) == 1
        assert completed[0][2]["meeting"] == "smoke/attempt-02/meeting.json"
        assert tmp_path / "smoke/attempt-01/meeting.json" in completed[0][3]
    else:
        with pytest.raises(ValueError, match="4 bounded smoke attempts"):
            generate.smoke(tmp_path)
        assert completed == []
    search = common.read(tmp_path / "smoke/search.json")
    assert len(calls) == len(overlaps)
    assert [c["seed"] for c in calls] == list(range(123, 123 + len(overlaps)))
    assert [c["boost_overlap_factor"] for c in calls] == [1.5, 5.0, 1.5, 5.0][:len(overlaps)]
    assert search["trials"][0]["accepted"] is False
    assert all((tmp_path / t["meeting"]).exists() for t in search["trials"])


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


def test_source_view_trims_only_edges_and_rebases_word_times(monkeypatch):
    from lhotse import AudioSource, Recording
    from streaming_asr.simulation import fastmss

    def recording(path, recording_id):
        return Recording(id=recording_id, sources=[AudioSource(type="file", channels=[0], source=path)],
                         sampling_rate=16000, num_samples=48000, duration=3)

    monkeypatch.setattr(Recording, "from_file", recording)
    monkeypatch.setattr(fastmss, "validate_audio", lambda p: dict(sha256="digest", duration=3))
    monkeypatch.setattr(fastmss, "sha256", lambda p: "digest")
    words = [dict(word="سلام", start=.5, end=1, score=.9),
             dict(word="دنیا", start=1.5, end=2, score=.9)]
    records = [dict(source_id=s, speaker=s, audio="/unused.wav", audio_sha256="digest",
                    alignment=dict(words=words, text=dict(normalized="سلام دنیا", original="سلام دنیا")))
               for s in ("a", "b")]
    full = list(fastmss.source_cutset(records))
    trimmed = list(fastmss.source_cutset(records, speech_padding_seconds=.05))
    assert full[0].start == 0 and full[0].duration == 3
    assert trimmed[0].start == pytest.approx(.45)
    assert trimmed[0].duration == pytest.approx(1.6)
    alignment = trimmed[0].supervisions[0].alignment["word"]
    assert [w.start for w in alignment] == pytest.approx([.05, 1.05])
    assert alignment[1].start - (alignment[0].start + alignment[0].duration) == pytest.approx(.5)
    assert trimmed[0].recording.sources == full[0].recording.sources
    assert words[0]["start"] == .5  # source evidence never mutated


@pytest.mark.parametrize("validation_ratio", [.1, .4])
def test_calibration_weights_durations_and_requires_disjoint_validation(tmp_path, monkeypatch, validation_ratio):
    scripts = Path(__file__).resolve().parents[1] / "scripts/persian_acoustic"
    spec = importlib.util.spec_from_file_location("pa_cal_common", scripts / "common.py")
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    monkeypatch.setitem(sys.modules, "common", common)
    spec = importlib.util.spec_from_file_location("pa_cal_generate", scripts / "generate.py")
    generate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generate)
    profile = dict(boost=5, hmm_params=dict(beta_ir=1.5, beta_bc=1.5))
    config = dict(seed=123, meeting_seconds=60, overlap_targets=[.1], generation=dict(speech_padding_seconds=.05),
                  calibration=dict(seconds=60, samples_per_factor=2, profiles=[profile], max_target_error=.08))
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(generate, "stage", lambda *a: nullcontext(True))
    monkeypatch.setattr(generate, "sources", lambda *a: ([], []))
    monkeypatch.setattr(generate, "budget", lambda *a: None)
    calls, completed = [], []

    def fake_simulate(cuts, rows, destination, **kwargs):
        calls.append(kwargs)
        if kwargs["seed"] == 123:
            overlap, duration = 0, 60
        elif kwargs["seed"] == 124:
            overlap, duration = 12, 72
        else:
            overlap, duration = validation_ratio * 60, 60
        return dict(actual_overlap=dict(overlap_timeline_ratio=overlap / duration,
                                         overlap_seconds=overlap, mixture_seconds=duration))

    monkeypatch.setattr(generate, "simulate", fake_simulate)
    monkeypatch.setattr(generate, "complete", lambda *a: completed.append(a))
    if validation_ratio == .1:
        generate.calibration(tmp_path)
        assert len(completed) == 1
    else:
        with pytest.raises(ValueError, match="Calibration/validation"):
            generate.calibration(tmp_path)
        assert completed == []
    report = common.read(tmp_path / "calibration/report.json")
    assert report["trials"][0]["mean"] == pytest.approx(12 / 132)
    assert [c["seed"] for c in calls] == [123, 124, 1123]
    assert all(c["duration"] == 60 and c["hmm_params"] == profile["hmm_params"] for c in calls)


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
