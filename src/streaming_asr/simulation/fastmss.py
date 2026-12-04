"""Reusable FastMSS adapter. No corpus-specific acquisition or SURT model edits."""
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from .contracts import overlap_metrics, validate_words
from .amplitude import overflow_attenuation

FASTMSS_REVISION = "43cdb64fe9ffd2b1b844009ab8ad7eaf7cd1fd80"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_audio(path):
    import numpy as np
    import soundfile as sf
    wave, sr = sf.read(path, dtype="float32")
    if sr != 16000 or wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all():
        raise ValueError("Expected readable finite mono 16kHz audio")
    peak = float(np.abs(wave).max())
    if not 0 < peak < 1:
        raise ValueError("Silent or clipped output")
    return dict(sample_rate=sr, channels=1, frames=len(wave), duration=len(wave) / sr,
                peak=peak, clipped_samples=int((np.abs(wave) >= 1).sum()), sha256=sha256(path))


def source_cutset(records, speech_padding_seconds=None):
    """Records contain validated mono WAV paths, text mappings and word times."""
    from lhotse import CutSet, MonoCut, Recording, SupervisionSegment
    from lhotse.supervision import AlignmentItem
    cuts = []
    seen = set()
    for row in records:
        if row["source_id"] in seen:
            raise ValueError("Duplicate source ID")
        seen.add(row["source_id"])
        info = validate_audio(row["audio"])
        if info["sha256"] != row["audio_sha256"]:
            raise ValueError("Source waveform changed after alignment")
        validate_words(row["alignment"]["words"], row["alignment"]["text"]["normalized"], info["duration"])
        recording = Recording.from_file(row["audio"], recording_id=row["source_id"])
        start, end = 0.0, recording.duration
        if speech_padding_seconds is not None:
            if not math.isfinite(speech_padding_seconds) or speech_padding_seconds < 0:
                raise ValueError("Invalid aligned speech padding")
            # Retain every aligned word and a small context margin. This is a
            # source view, not a rewritten waveform or compressed internal gaps.
            words = row["alignment"]["words"]
            start = max(0, math.floor((words[0]["start"] - speech_padding_seconds) * 16000)) / 16000
            end = min(recording.num_samples, math.ceil((words[-1]["end"] + speech_padding_seconds) * 16000)) / 16000
        supervision = SupervisionSegment(
            id=row["source_id"], recording_id=recording.id, start=0,
            duration=end - start, channel=0, speaker=row["speaker"], language="Farsi",
            text=row["alignment"]["text"]["normalized"],
            alignment={"word": [AlignmentItem(symbol=w["word"], start=w["start"] - start,
                                                duration=w["end"] - w["start"], score=w["score"])
                                for w in row["alignment"]["words"]]},
            custom={"source_id": row["source_id"], "original_text": row["alignment"]["text"]["original"],
                    "source_view_start": start, "source_view_end": end,
                    "speech_padding_seconds": speech_padding_seconds})
        cut = MonoCut(id=row["source_id"], start=start, duration=end - start, channel=0,
                      recording=recording, supervisions=[supervision])
        cuts.append(cut)
    if len({c.supervisions[0].speaker for c in cuts}) < 2:
        raise ValueError("At least two distinct source speakers are required")
    result = CutSet.from_cuts(cuts)
    from lhotse.qa import validate_cut_set
    validate_cut_set(result)
    return result


def simulate(cuts, source_records, destination, *, seed, duration, target_overlap,
             boost_overlap_factor, speakers=2, reverberate=False, rirs=None,
             add_noise=False, noise_files=None, hmm_params=None, retain_raw=False,
             overflow_peak_target=0.99):
    """One exclusive meeting directory; reusable for N-speaker future datasets.

    Noise/RIR assets are supplied by the caller, never downloaded here. Pilot
    callers enforce N=2; the adapter itself supports larger speaker counts.
    """
    import numpy as np
    import soundfile as sf
    import torch
    from lhotse import CutSet, MonoCut
    from lhotse.augmentation.loudness import normalize_loudness
    from lhotse.qa import validate_cut_set
    from omegaconf import OmegaConf
    from fastmss.simulator import ConversationalMeetingSimulator
    if duration <= 0 or speakers < 2 or not 0 <= target_overlap < 1:
        raise ValueError("Invalid meeting configuration")
    if reverberate and rirs is None:
        raise ValueError("Supply pinned precomputed RIR groups for reverberation")
    augmentation_assets = {}
    if rirs is not None:
        rirs = sorted(sorted(str(Path(p).resolve()) for p in group) for group in rirs)
        for group in rirs:
            for name in group:
                path = Path(name)
                augmentation_assets[str(path)] = sha256(path)
                direct = path.with_name(path.stem + "-anechoic.flac")
                augmentation_assets[str(direct)] = sha256(direct)
    if noise_files is not None:
        noise_files = sorted(str(Path(p).resolve()) for p in noise_files)
        for name in noise_files:
            augmentation_assets[name] = sha256(name)
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    raw = destination / "fastmss"
    raw.mkdir()
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    by_speaker = defaultdict(list)
    for cut in cuts:
        by_speaker[cut.supervisions[0].speaker].append(cut)
    if len(by_speaker) < speakers:
        raise ValueError("Insufficient distinct source speakers")
    # Stable input ordering; upstream's PID-based multiprocessing seeding is
    # deliberately avoided. UUID filenames do not affect signal generation.
    by_speaker = {k: sorted(v, key=lambda c: c.id) for k, v in sorted(by_speaker.items())}
    cfg = OmegaConf.create(dict(
        samplerate=16000, duration=duration, min_max_spk=[speakers, speakers],
        max_concurrent_speakers=speakers, start_offset=0,
        hmm_params=hmm_params or {"p_ind": [0.25, 0.25, 0.25, 0.25]},
        hmm_fit_transitions_to=None, use_markov=False,
        boost_overlap_factor=boost_overlap_factor, base_gain=[-30, -20], rel_gain=[-3, 3],
        use_fir=False, speed_perturb=False, reverberate=reverberate, reverb_prob=1.0,
        save_spk=True, save_anechoic=False, add_noise=add_noise,
        noise_probability_global=1.0, noise_rel_gain=[-20, -3]))
    simulator = ConversationalMeetingSimulator(cfg, raw, by_speaker, rirs=rirs, noise_files=noise_files)
    recording, supervisions = simulator.gen_audio(str(seed))
    # Upstream places waveform samples at int(offset * sr), but retains the
    # unsnapped float in supervisions. Match metadata to actual sample placement.
    for supervision in supervisions:
        snapped = int(supervision.start * 16000) / 16000
        shift = snapped - supervision.start
        supervision.start = snapped
        supervision.alignment["word"] = [w.with_offset(shift) for w in supervision.alignment["word"]]
    wave, sr = sf.read(recording.sources[0].source, dtype="float32")
    if sr != 16000 or wave.ndim != 1 or not np.isfinite(wave).all():
        raise ValueError("Unexpected FastMSS audio")
    if np.any(np.abs(wave) >= 1 - 1 / 32768):
        raise ValueError("FastMSS PCM16 mixture is clipped before final normalization")
    # Same loudness transform as accepted LibriCSS. A common scalar gain keeps
    # reference signals synchronized and on the same amplitude scale.
    normalized = normalize_loudness(wave[None, :], target=-23.0, sampling_rate=sr)[0]
    denominator = float(np.dot(wave.astype("float64"), wave.astype("float64")))
    if denominator <= 0:
        raise ValueError("Silent mixture")
    gain = float(np.dot(wave.astype("float64"), normalized.astype("float64")) / denominator)
    if not np.allclose(wave * gain, normalized, rtol=2e-5, atol=1e-7):
        raise ValueError("Loudness normalization is not a shared linear gain")
    actual_speakers = sorted({s.speaker for s in supervisions})
    if len(actual_speakers) != speakers:
        raise ValueError("Simulator did not use exactly the requested speakers")
    raw_references = {}
    for speaker in actual_speakers:
        ref_wave, ref_sr = sf.read(raw / f"{recording.id}-spk-{speaker}.wav", dtype="float32")
        if ref_sr != sr or ref_wave.shape != wave.shape:
            raise ValueError("Reference/mixture audio length differs")
        if not np.isfinite(ref_wave).all() or np.any(np.abs(ref_wave) >= 1 - 1 / 32768):
            raise ValueError("FastMSS PCM16 reference is nonfinite or clipped before final normalization")
        raw_references[speaker] = ref_wave
    requested_peaks = {"input.wav": float(np.abs(normalized).max())}
    requested_peaks.update({f"speaker_{i + 1}.wav": float(np.abs(raw_references[s] * gain).max())
                            for i, s in enumerate(actual_speakers)})
    attenuation = overflow_attenuation(requested_peaks, overflow_peak_target)
    normalization = dict(policy="target -23 LUFS; attenuate all streams together only on full-scale overflow",
                         requested_peaks=requested_peaks, requested_gain=gain,
                         overflow_peak_target=overflow_peak_target, attenuation=attenuation,
                         attenuation_db=20 * math.log10(attenuation),
                         target_lufs=-23.0, estimated_lufs=-23.0 + 20 * math.log10(attenuation),
                         lufs_definition="loudness target plus applied attenuation; not independently metered",
                         raw_mixture_peak=float(np.abs(wave).max()),
                         raw_reference_peaks={s: float(np.abs(x).max()) for s, x in raw_references.items()})
    with (destination / "normalization.json").open("x") as stream:
        json.dump(normalization, stream, indent=2, allow_nan=False)
    normalized = normalized * attenuation
    gain *= attenuation
    # Accepted English path persists float WAV; keep exact model input readable.
    mix_path = destination / "input.wav"
    sf.write(mix_path, normalized, sr, subtype="FLOAT")
    try:
        audio_info = validate_audio(mix_path)
    except ValueError as error:
        raise ValueError(f"input.wav: {error}; inspect normalization.json") from None
    total = audio_info["duration"]
    source_lookup = {r["source_id"]: r for r in source_records}
    source_cuts = {c.id: c for c in cuts}
    source_views = {c.id: dict(start=c.start, duration=c.duration) for c in cuts}
    activity, spans, references, source_usage, fragment_usage = defaultdict(list), [], {}, Counter(), Counter()
    for index, speaker in enumerate(actual_speakers):
        ref_wave = raw_references[speaker]
        reference = destination / f"speaker_{index + 1}.wav"
        sf.write(reference, ref_wave * gain, sr, subtype="FLOAT")
        try:
            references[speaker] = dict(path=str(reference), **validate_audio(reference))
        except ValueError as error:
            raise ValueError(f"{reference.name}: {error}; inspect normalization.json") from None
    transcripts = defaultdict(list)
    for supervision in sorted(supervisions, key=lambda s: (s.start, s.id)):
        source_cut_id = supervision.custom["original_cut_id"]
        source_supervision = source_cuts[source_cut_id].supervisions[0]
        source_id = source_supervision.custom["source_id"]
        source = source_lookup[source_id]
        source_usage[source_id] += 1
        fragment_usage[source_cut_id] += 1
        words = [dict(word=w.symbol, start=w.start, end=w.start + w.duration, score=w.score)
                 for w in supervision.alignment["word"]]
        validate_words(words, supervision.text, total)
        if any(w["start"] < supervision.start - 1e-5 or
               w["end"] > supervision.end + 1e-5 for w in words):
            raise ValueError("Meeting word timestamps exceed source placement")
        activity[supervision.speaker].extend((w["start"], w["end"]) for w in words)
        original_text = source_supervision.custom["original_text"]
        transcripts[supervision.speaker].append(original_text)
        spans.append(dict(speaker=supervision.speaker, start=supervision.start,
                          end=supervision.end, source_id=source_id, source_cut_id=source_cut_id,
                          source_view=source_views[source_cut_id],
                          original=original_text,
                          normalized=supervision.text, words=words,
                          simulation=supervision.custom))
        # Upstream retains only original_cut_id. Restore reproducible source
        # metadata on the final Lhotse output without changing FastMSS itself.
        supervision.custom.update(source_reference=source,
                                   source_view=source_views[source_cut_id],
                                   source_segment=source_supervision.custom.get("source_segment"),
                                   simulation_seed=seed, target_overlap=target_overlap)
    for index, speaker in enumerate(actual_speakers):
        (destination / f"speaker_{index + 1}.txt").write_text("\n".join(transcripts[speaker]) + "\n")
    recording.sources[0].source = str(mix_path)
    cut = MonoCut(id=destination.name, start=0, duration=total, channel=0,
                  recording=recording, supervisions=supervisions)
    manifest = CutSet.from_cuts([cut])
    validate_cut_set(manifest)
    manifest.to_file(destination / "cuts.jsonl.gz")
    metrics = overlap_metrics(activity, total)
    utterance_metrics = overlap_metrics({s: [(x.start, x.end) for x in supervisions if x.speaker == s]
                                        for s in actual_speakers}, total)
    receipt = dict(schema="aligned-meeting/1", seed=seed, target_overlap=target_overlap,
                   actual_overlap=metrics, utterance_extent_overlap=utterance_metrics,
                   fastmss_revision=FASTMSS_REVISION,
                   augmentation_assets=augmentation_assets, rir_groups=rirs, noise_files=noise_files,
                   config=OmegaConf.to_container(cfg), audio=dict(path=str(mix_path), **audio_info),
                   references=references, placements=spans, source_usage=dict(source_usage),
                   source_fragment_usage=dict(fragment_usage),
                   source_pool={s: dict(views=len(cs), mean_view_seconds=sum(c.duration for c in cs) / len(cs),
                                        minimum_view_seconds=min(c.duration for c in cs),
                                        maximum_view_seconds=max(c.duration for c in cs)) for s, cs in by_speaker.items()},
                   source_sampling="uniform source views per selected speaker; segmented mode is not uniform original-clip sampling",
                   common_loudness_gain=gain, loudness_lufs=normalization["estimated_lufs"],
                   loudness_target_lufs=-23.0, normalization=normalization,
                   timestamp_quantization="source placements snapped to actual floor(offset*16000) samples; word times shifted by identical amount",
                   source_reuse_allowed=True, source_duration_is_not_mixture_duration=True,
                   amplitude_note="FastMSS raw outputs are PCM16; final mix/references use common gain and FLOAT WAV",
                   random_contract="Python/NumPy/Torch seed per meeting; sorted sources; no PID seed; UUID names are nondeterministic")
    raw_files = {p.name: dict(bytes=p.stat().st_size, sha256=sha256(p)) for p in raw.glob("*.wav")}
    receipt["raw_fastmss"] = dict(files=raw_files, retained=retain_raw)
    if not retain_raw:
        # These are transient files created exclusively by THIS invocation in
        # a new directory. Prior runs/cache/source files are never removed.
        for name in raw_files:
            (raw / name).unlink()
    (raw / "receipts.json").write_text(json.dumps(receipt["raw_fastmss"], indent=2) + "\n")
    receipt["files"] = {str(p.relative_to(destination)): sha256(p)
                        for p in sorted(destination.rglob("*")) if p.is_file()}
    with (destination / "meeting.json").open("x") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return receipt
