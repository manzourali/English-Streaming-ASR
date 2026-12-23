"""Read the four-group catalogue without copying source corpora into working."""

from pathlib import Path

if __package__:
    from .cft_audio import decode_pcm, digest, render_noise
    from .cft_mounted_audio import MountedAudioReader
else:
    from cft_audio import decode_pcm, digest, render_noise
    from cft_mounted_audio import MountedAudioReader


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
        pcm, facts = decode_pcm(data, max_seconds=row["max_seconds"])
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
