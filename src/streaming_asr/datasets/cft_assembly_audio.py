"""Read the four-group catalogue without copying source corpora into working."""

import io
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

if __package__:
    from .cft_audio import InvalidRecord, SAMPLE_RATE, digest, render_noise
    from .cft_mounted_audio import MountedAudioReader
else:
    from cft_audio import InvalidRecord, SAMPLE_RATE, digest, render_noise
    from cft_mounted_audio import MountedAudioReader


def decode_cv27_mp3(data, *, max_seconds):
    """Use decoded MP3 samples, not the estimated container frame count.

    Keep the common CFT 16 kHz PCM16 quantization and quality statistics.
    Bound the read so an overly long clip cannot consume excessive memory.
    """
    try:
        with sf.SoundFile(io.BytesIO(data)) as stream:
            rate, channels, header_frames = stream.samplerate, stream.channels, stream.frames
            if rate <= 0 or channels < 1:
                raise InvalidRecord("invalid_source_rate_or_channels")
            wave = stream.read(int(max_seconds * rate) + 1, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError) as error:
        raise InvalidRecord("audio_decode_failure") from error
    frames = len(wave)
    if frames < 1 or frames > int(max_seconds * rate):
        raise InvalidRecord("invalid_decoded_duration")
    if wave.shape != (frames, channels) or not np.isfinite(wave).all():
        raise InvalidRecord("invalid_decoded_waveform")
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
    return pcm, {"original_sample_rate": rate, "original_channels": channels, "original_samples": frames,
                 "mp3_header_frames": header_frames, "mp3_decoded_frames": frames,
                 "mp3_header_frame_difference": header_frames - frames,
                 "sample_rate": SAMPLE_RATE, "num_samples": len(pcm), "duration": len(pcm) / SAMPLE_RATE,
                 "rms_dbfs": 20 * math.log10(max(rms, 1e-12)), "low_energy_frame_dbfs_p10": floor_dbfs,
                 "clipped_fraction": clipped, "waveform_sha256": digest(pcm.tobytes()),
                 "original_sha256": digest(data), "decoder": "cv27_mp3_actual_frames_v2"}


class AssemblyAudioReader(MountedAudioReader):
    """CV27 retains original MP3 bytes; other sources retain their storage contract."""

    def read(self, row):
        if row.get("storage") != "cv27_mp3_tar":
            return super().read(row)
        folder = Path(self.shard_paths[row["shard_id"]])
        archive = folder / "audio.tar"
        name = row["audio_member"]
        if Path(name).name != name or not name.endswith(".mp3"):
            raise ValueError("Invalid CV27 member name")
        if archive.is_file():
            with archive.open("rb") as stream:
                stream.seek(row["audio_offset"])
                data = stream.read(row["audio_bytes"])
        else:
            if folder not in self.extracted:
                index = {}
                for path in folder.rglob("*.mp3"):
                    if path.name in index:
                        raise ValueError("Ambiguous extracted CV27 member")
                    index[path.name] = path
                self.extracted[folder] = index
            data = self.extracted[folder][name].read_bytes()
        if len(data) != row["audio_bytes"] or digest(data) != row["original_sha256"]:
            raise ValueError(f"CV27 audio content differs: {row['id']}")
        pcm, facts = decode_cv27_mp3(data, max_seconds=row["max_seconds"])
        if facts["waveform_sha256"] != row["waveform_sha256"] or facts["num_samples"] != row["num_samples"]:
            raise ValueError(f"CV27 waveform differs: {row['id']}")
        return pcm

    def render(self, row, noise_by_id):
        """Render the catalogue's declared condition, with one base recording per ID."""
        speech = self.read(row)
        if row["condition"] != "synthetic":
            return speech, None
        recipe = row["noise_recipe"]
        noise = noise_by_id[recipe["noise_id"]]
        if noise["split"] != row["split"] or noise["waveform_sha256"] != recipe["noise_sha256"]:
            raise ValueError("Synthetic noise differs from the frozen assignment")
        return render_noise(speech, self.read(noise), recipe)
