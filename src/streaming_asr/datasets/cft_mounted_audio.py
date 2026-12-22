"""Read CFT audio from a mounted FLAC file or a verified prepared tar/extracted shard."""

import hashlib
import io
from pathlib import Path
import tarfile

import soundfile as sf

if __package__:
    from .cft_audio import SAMPLE_RATE, decode_pcm, digest, read_record as read_tar_record, render_noise
else:
    # Standalone Kaggle notebooks embed these modules in the same source folder.
    from cft_audio import SAMPLE_RATE, decode_pcm, digest, read_record as read_tar_record, render_noise


def locate_dataset(inputs, kaggle_ref, override=None):
    if override:
        location = Path(override)
        if not location.is_dir():
            raise FileNotFoundError(f"Invalid mount override: {location}")
        return location
    inputs = Path(inputs)
    owner, slug = kaggle_ref.split("/", 1)
    candidates = [inputs / "datasets" / owner / slug, inputs / owner / slug, inputs / slug]
    found = {path.resolve(): path for path in candidates if path.is_dir()}
    if len(found) != 1:
        raise RuntimeError(f"Expected one mounted input for {kaggle_ref}. Found {list(found.values())}; set MOUNT_OVERRIDE.")
    return next(iter(found.values()))


def relative_file(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe relative input path: {relative}")
    return Path(root) / path


def extracted_index(folder):
    index = {}
    for path in Path(folder).rglob("*.flac"):
        if not path.is_file():
            continue
        if path.name in index:
            raise ValueError(f"Ambiguous extracted FLAC name in {Path(folder).name}: {path.name}")
        index[path.name] = path
    return index


def extracted_bytes(index, row):
    name = row["audio_member"]
    if Path(name).name != name or not name.endswith(".flac"):
        raise ValueError("Invalid manifest audio member name")
    if name not in index:
        raise FileNotFoundError(f"Missing extracted FLAC {name}; recover the original saved shard")
    data = index[name].read_bytes()
    if len(data) != row["audio_bytes"] or digest(data) != row["flac_sha256"]:
        raise ValueError(f"Extracted FLAC digest/size mismatch: {name}")
    return data


def verify_virtual_tar(folder, rows, expected, retained):
    """Prove equality to the old USTAR receipt without recreating a tar on disk."""
    index = extracted_index(folder)
    signature = hashlib.sha256()
    seen = set()
    offset = 0
    for row in rows:
        name = row["audio_member"]
        if name in seen:
            raise ValueError(f"Repeated archive member: {name}")
        data = extracted_bytes(index, row)
        member = tarfile.TarInfo(name)
        member.size, member.mode = len(data), 0o600
        header = member.tobuf(format=tarfile.USTAR_FORMAT)
        if len(header) != tarfile.BLOCKSIZE or row["audio_offset"] != offset + len(header):
            raise ValueError("Original archive offset mismatch")
        padding = (-len(data)) % tarfile.BLOCKSIZE
        signature.update(header)
        signature.update(data)
        signature.update(b"\0" * padding)
        offset += len(header) + len(data) + padding
        seen.add(name)
    signature.update(b"\0" * (2 * tarfile.BLOCKSIZE))
    offset += 2 * tarfile.BLOCKSIZE
    tail = (-offset) % tarfile.RECORDSIZE
    signature.update(b"\0" * tail)
    if len(seen) != retained or seen != set(index):
        raise ValueError(f"Extracted archive member inventory mismatch in {Path(folder).name}")
    if offset + tail != expected["bytes"] or signature.hexdigest() != expected["sha256"]:
        raise ValueError(f"Reconstructed archive SHA-256 mismatch in {Path(folder).name}")
    return index


class MountedAudioReader:
    """One reader for legacy Neyshekar/HF shards and native LibriSpeech references."""

    def __init__(self, shard_paths, mounts, extracted=None):
        self.shard_paths = shard_paths
        self.mounts = mounts
        self.extracted = {} if extracted is None else extracted

    def read(self, row):
        if row.get("storage") == "mounted_flac":
            path = relative_file(self.mounts[row["mounted_dataset_ref"]], row["mounted_relative_path"])
            data = path.read_bytes()
            if len(data) != row["original_bytes"] or digest(data) != row["original_sha256"]:
                raise ValueError(f"Mounted input digest mismatch: {row['id']}")
            pcm, measured = decode_pcm(data, max_seconds=row["max_seconds"])
            if (measured["waveform_sha256"] != row["waveform_sha256"] or measured["num_samples"] != row["num_samples"]
                    or measured["sample_rate"] != SAMPLE_RATE):
                raise ValueError(f"Mounted waveform contract mismatch: {row['id']}")
            return pcm
        folder = Path(self.shard_paths[row["shard_id"]])
        if (folder / "audio.tar").is_file():
            return read_tar_record(folder, row)
        if folder not in self.extracted:
            self.extracted[folder] = extracted_index(folder)
        data = extracted_bytes(self.extracted[folder], row)
        pcm, rate = sf.read(io.BytesIO(data), dtype="int16")
        if (rate != SAMPLE_RATE or pcm.ndim != 1 or len(pcm) != row["num_samples"]
                or digest(pcm.astype("<i2").tobytes()) != row["waveform_sha256"]):
            raise ValueError("Extracted waveform contract mismatch")
        return pcm

    def variant(self, row, noise_by_id, *, noisy=None):
        speech = self.read(row)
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
        return render_noise(speech, self.read(noise), recipe)
