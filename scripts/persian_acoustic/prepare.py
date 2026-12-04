"""Decode only bounded acquired clips; quarantine bad Persian alignments."""
import math
from pathlib import Path

from common import ROOT, budget, complete, read, sha256, stage, verify_seal, write


def align(run, model_dir):
    with stage(run, "alignment") as execute:
        if not execute:
            return
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
        from streaming_asr.simulation.alignment import PersianCTCAligner
        from streaming_asr.simulation.fastmss import source_cutset
        acquisition = read(run / "acquisition-completed.json")
        verify_seal(run, acquisition["files"])
        cfg = read(run / "config.json")
        manifest = read(Path(model_dir) / "model-receipt.json")
        if manifest["model"] != cfg["alignment"]["model"] or manifest["revision"] != cfg["alignment"]["revision"]:
            raise ValueError("Persian alignment model identity mismatch")
        for name, digest in manifest["files"].items():
            path = (Path(model_dir) / name).resolve()
            if not path.is_relative_to(Path(model_dir).resolve()) or sha256(path) != digest:
                raise ValueError("Persian model file changed after acquisition")
        aligner = PersianCTCAligner(str(model_dir), min_word_score=cfg["alignment"]["minimum_word_score"])
        folder = run / "alignment"
        folder.mkdir()
        accepted, rejected, decoded_total = [], [], 0.0
        for row in read(run / "acquisition/sources.json"):
            source_id = row["source_id"]
            clip = folder / source_id
            clip.mkdir()
            decoded_seconds = None
            try:
                if sha256(row["audio"]) != row["original_sha256"]:
                    raise ValueError("Source checksum mismatch")
                info = sf.info(row["audio"])
                # Do not let an MP3 header estimate truncate decoding. This is
                # the same explicit bounded-read approach as the prior pilot.
                with sf.SoundFile(row["audio"]) as stream:
                    sr = stream.samplerate
                    cap = int(cfg["alignment"]["maximum_clip_seconds"] * sr)
                    wave = stream.read(cap + 1, dtype="float32")
                    if len(wave) > cap or len(stream.read(1, dtype="float32")):
                        raise ValueError("Source exceeds bounded decoded duration")
                if wave.ndim != 1 or not np.isfinite(wave).all() or not len(wave):
                    raise ValueError("CV source is not finite nonempty single-speaker mono audio")
                decoded_seconds = len(wave) / sr
                decoded_total += decoded_seconds
                if not cfg["alignment"]["minimum_clip_seconds"] <= decoded_seconds <= cfg["alignment"]["maximum_clip_seconds"]:
                    raise ValueError("Actual decoded source duration out of bounds")
                if float(np.abs(wave).max()) >= 1:
                    raise ValueError("Clipped source audio")
                if sr != 16000:
                    divisor = math.gcd(sr, 16000)
                    wave = resample_poly(wave, 16000 // divisor, sr // divisor).astype("float32")
                if not np.isfinite(wave).all() or not 0 < float(np.abs(wave).max()) < 1:
                    raise ValueError("Resampled source is silent/nonfinite/clipped")
                budget(run, wave.nbytes)
                path = clip / "source.wav"
                sf.write(path, wave, 16000, subtype="FLOAT")
                result = aligner.align_text(wave, 16000, row["sentence"])
                record = dict(row, audio=str(path), audio_sha256=sha256(path),
                              source_audio=row["audio"], decoded_source_seconds=decoded_seconds,
                              header_reported_seconds=info.duration,
                              header_minus_decoded_seconds=info.duration - decoded_seconds,
                              resampled_from=sr, alignment=result)
                write(clip / "aligned.json", record)
                accepted.append(record)
            except Exception as error:
                # All source preparation failures quarantine the clip. Store
                # error types, not raw library messages with possible URLs.
                rejection = dict(source_id=source_id, error_type=type(error).__name__,
                                 decoded_seconds=decoded_seconds,
                                 reason=str(error) if isinstance(error, ValueError) else "decode_or_alignment_backend_failure")
                write(clip / "quarantine.json", rejection)
                rejected.append(rejection)
        write(folder / "accepted.json", accepted)
        write(folder / "rejected.json", rejected)
        if len(accepted) < cfg["source"]["minimum_clips"] or len({r["speaker"] for r in accepted}) < 2:
            raise ValueError("Insufficient reliable Persian word alignments; no FastMSS fallback")
        cuts = source_cutset(accepted)
        cuts.to_file(folder / "cuts.jsonl.gz")
        report = dict(source_clips=len(accepted) + len(rejected), aligned_clips=len(accepted),
                      failed_clips=len(rejected), speakers=len({r["speaker"] for r in accepted}),
                      unique_source_seconds=sum(r["decoded_source_seconds"] for r in accepted),
                      total_decoded_source_seconds=decoded_total,
                      header_discrepancies=sum(abs(r["header_minus_decoded_seconds"]) > 0.02 for r in accepted),
                      source_integrity_limit="full-archive checksum/authenticity not verified; prior MP3 duration gate remains open",
                      word_coverage=1.0, minimum_word_score=cfg["alignment"]["minimum_word_score"],
                      timing_quality="automatic structural/confidence gate; listen and inspect word times during user review",
                      model=manifest)
        write(folder / "report.json", report)
        complete(run, "alignment", report, [p for p in folder.rglob("*") if p.is_file()])
