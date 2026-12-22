"""Portable waveform preparation and deterministic additive-noise rendering."""

import hashlib
import io
import math
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16000


class InvalidRecord(ValueError):
    """An individual recording failed a measured eligibility check."""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stable_int(*values):
    return int(digest("\0".join(map(str, values)).encode())[:16], 16)


def normalize_reference(text, language):
    if not isinstance(text, str):
        raise InvalidRecord("missing_reference")
    if any(unicodedata.category(char) in {"Cc", "Cs"} and not char.isspace() for char in text):
        raise InvalidRecord("invalid_reference_control")
    if any(piece in text for piece in ("<blk>", "<sos/eos>", "<unk>", "▁")):
        raise InvalidRecord("reserved_token_in_reference")
    if language == "fa":
        # Match the existing Persian tokenizer training normalization, including ZWNJ.
        text = unicodedata.normalize("NFC", text.translate(str.maketrans({"ي": "ی", "ك": "ک"})))
        expected = "ARABIC"
    else:
        for marker in ("<COMMA>", "<PERIOD>", "<QUESTIONMARK>", "<EXCLAMATIONPOINT>"):
            text = text.replace(marker, " ")
        if "<" in text or ">" in text:
            raise InvalidRecord("unresolved_transcript_marker")
        text = unicodedata.normalize("NFKC", text).upper()
        expected = "LATIN"
    text = " ".join(text.split())
    if not any(char.isalpha() and expected in unicodedata.name(char, "") for char in text):
        raise InvalidRecord("missing_expected_script")
    return text


def decode_pcm(data, *, max_seconds):
    """Decode the embedded bytes, downmix, truly resample and quantize once."""
    try:
        with sf.SoundFile(io.BytesIO(data)) as stream:
            rate, channels, frames = stream.samplerate, stream.channels, stream.frames
            if rate <= 0 or channels < 1 or frames < 1 or frames / rate > max_seconds:
                raise InvalidRecord("invalid_source_duration_or_rate")
            wave = stream.read(dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError) as error:
        raise InvalidRecord("audio_decode_failure") from error
    if wave.shape != (frames, channels) or not np.isfinite(wave).all():
        raise InvalidRecord("invalid_waveform")
    wave = wave.mean(axis=1, dtype=np.float32)
    if rate != SAMPLE_RATE:
        divisor = math.gcd(rate, SAMPLE_RATE)
        wave = resample_poly(wave, SAMPLE_RATE // divisor, rate // divisor)
    expected = math.ceil(frames * SAMPLE_RATE / rate)
    if len(wave) != expected or not np.isfinite(wave).all():
        raise InvalidRecord("resample_length_or_finite_failure")
    clipped = float(np.mean(np.abs(wave) >= 0.999))
    pcm = np.rint(np.clip(wave, -1.0, 32767 / 32768) * 32768).astype("<i2")
    scaled = pcm.astype(np.float64) / 32768
    rms = math.sqrt(float(np.mean(scaled ** 2)))
    frame_length = SAMPLE_RATE // 50
    frame_count = len(scaled) // frame_length
    floor_dbfs = None
    if frame_count:
        frame_power = np.mean(scaled[:frame_count * frame_length].reshape(frame_count, frame_length) ** 2, axis=1)
        floor_dbfs = float(10 * np.log10(max(float(np.quantile(frame_power, 0.1)), 1e-24)))
    return pcm, {"original_sample_rate": rate, "original_channels": channels,
                 "original_samples": frames, "sample_rate": SAMPLE_RATE,
                 "num_samples": len(pcm), "duration": len(pcm) / SAMPLE_RATE,
                 "rms_dbfs": 20 * math.log10(max(rms, 1e-12)),
                 "low_energy_frame_dbfs_p10": floor_dbfs,
                 "clipped_fraction": clipped, "waveform_sha256": digest(pcm.tobytes()),
                 "original_sha256": digest(data)}


def flac_bytes(pcm):
    out = io.BytesIO()
    sf.write(out, pcm, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    data = out.getvalue()
    restored, rate = sf.read(io.BytesIO(data), dtype="int16")
    if rate != SAMPLE_RATE or not np.array_equal(restored, pcm):
        raise RuntimeError("Stored FLAC did not reproduce the prepared waveform")
    return data


def read_record(shard, row):
    """Read a portable record directly from its uncompressed tar shard."""
    with (Path(shard) / "audio.tar").open("rb") as stream:
        stream.seek(row["audio_offset"])
        data = stream.read(row["audio_bytes"])
    if digest(data) != row["flac_sha256"]:
        raise ValueError("Stored audio digest mismatch")
    pcm, rate = sf.read(io.BytesIO(data), dtype="int16")
    if (rate != SAMPLE_RATE or pcm.ndim != 1 or len(pcm) != row["num_samples"]
            or digest(pcm.astype("<i2").tobytes()) != row["waveform_sha256"]):
        raise ValueError("Stored waveform contract mismatch")
    return pcm


def noise_recipe(row, candidates, seed, snrs):
    """Select a fixed noise recording and SNR for a given base clip and split."""
    # The caller supplies the complete bank for this split, sorted by recording ID.
    if not candidates or candidates[0]["split"] != row["split"]:
        raise ValueError("No noise bank for the speech split")
    key = stable_int(seed, row["id"], row["split"], "noise")
    noise = candidates[key % len(candidates)]
    return {"noise_id": noise["id"], "noise_sha256": noise["waveform_sha256"],
            "snr_db": snrs[stable_int(key, "snr") % len(snrs)],
            "offset_samples": stable_int(key, "offset") % noise["num_samples"],
            "seed": seed, "algorithm": "rms_additive_v1"}


def render_noise(speech_pcm, noise_pcm, recipe):
    """Render exact-length noisy speech and return measured pre-quantization SNR."""
    speech = speech_pcm.astype(np.float64) / 32768
    noise_signal = noise_pcm.astype(np.float64) / 32768
    if len(speech) == 0 or len(noise_signal) == 0:
        raise ValueError("Empty speech or noise")
    offset = recipe["offset_samples"]
    indices = (np.arange(len(speech)) + offset) % len(noise_signal)
    noise = noise_signal[indices]
    speech_power = float(np.mean(speech ** 2))
    noise_power = float(np.mean(noise ** 2))
    if noise_power <= 1e-12:
        # A long environmental recording may contain a silent interval.
        offset = int(np.argmax(np.abs(noise_signal)))
        indices = (np.arange(len(speech)) + offset) % len(noise_signal)
        noise = noise_signal[indices]
        noise_power = float(np.mean(noise ** 2))
    if min(speech_power, noise_power) <= 1e-12:
        raise ValueError("Silent speech or selected noise region")
    noise *= math.sqrt(speech_power / (noise_power * 10 ** (recipe["snr_db"] / 10)))
    measured = 10 * math.log10(speech_power / float(np.mean(noise ** 2)))
    mixture = speech + noise
    gain = min(1.0, 0.98 / max(float(np.max(np.abs(mixture))), 1e-12))
    pcm = np.rint(mixture * gain * 32768).astype("<i2")
    return pcm, {"measured_snr_db": measured, "common_gain": gain,
                 "actual_offset_samples": offset, "waveform_sha256": digest(pcm.tobytes())}


def read_variant(shard_paths, row, noise_by_id, *, noisy=None):
    """Resolve a catalogue row into the 16 kHz PCM consumed by ASR."""
    speech = read_record(shard_paths[row["shard_id"]], row)
    if noisy is None:
        noisy = row.get("augmentation") == "required_musan"
    if not noisy:
        return speech, None
    recipe = row.get("noise_recipe")
    if not recipe:
        raise ValueError("The complete frozen noise bank and recipe are required")
    noise = noise_by_id[recipe["noise_id"]]
    if noise["split"] != row["split"] or noise["waveform_sha256"] != recipe["noise_sha256"]:
        raise ValueError("Noise assignment differs from the frozen recipe")
    noise_pcm = read_record(shard_paths[noise["shard_id"]], noise)
    return render_noise(speech, noise_pcm, recipe)
