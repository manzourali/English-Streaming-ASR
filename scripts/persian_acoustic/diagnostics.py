"""Read-only hooks on the exact accepted LibriCSS load()/decode() functions."""
import hashlib
from pathlib import Path
import signal
import sys
import time

from common import ROOT, budget, complete, read, sha256, stage, verify_seal, write


def tensor_stats(value):
    import torch
    x = value.detach().float()
    finite = torch.isfinite(x)
    values = x[finite]
    return dict(shape=list(x.shape), count=x.numel(), nan=int(torch.isnan(x).sum()),
                inf=int(torch.isinf(x).sum()), zero_ratio=float((x == 0).float().mean()),
                mean=float(values.mean()) if values.numel() else None,
                std=float(values.std(unbiased=False)) if values.numel() else None,
                minimum=float(values.min()) if values.numel() else None,
                maximum=float(values.max()) if values.numel() else None)


def posterior_stats(logits, blank=0):
    probabilities = logits.detach().float().softmax(-1)
    blank_probs = probabilities[..., blank]
    return dict(blank=tensor_stats(blank_probs),
                mean_max_posterior=float(probabilities.max(-1).values.mean()),
                mean_entropy=float(-(probabilities * probabilities.clamp_min(1e-30).log()).sum(-1).mean()))


def windows(value, width):
    """Numerical stability across output time windows, NOT streaming delivery."""
    x = value.detach()
    result = []
    for start in range(0, x.shape[1], width):
        result.append(dict(start_frame=start, **tensor_stats(x[:, start:start + width])))
    return result


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class Hooks:
    def __init__(self, model):
        self.encoder = None
        self.mask = None
        self.joint_calls = []
        self.handles = [model.mask_encoder.register_forward_hook(self.mask_hook),
                        model.encoder.register_forward_hook(self.encoder_hook),
                        model.joiner.register_forward_hook(self.joint_hook)]

    def mask_hook(self, module, args, output):
        self.mask = output.detach()

    def encoder_hook(self, module, args, output):
        self.encoder = output[0].detach()

    def joint_hook(self, module, args, output):
        self.joint_calls.append(dict(tensor=tensor_stats(output), posterior=posterior_stats(output)))

    def close(self):
        for handle in self.handles:
            handle.remove()


def evaluate(run, icefall, assets, full=False):
    name = "full-inference" if full else "inference"
    with stage(run, name, resumable=full) as execute:
        if not execute:
            return
        import torch
        import soundfile as sf
        from lhotse.features.kaldifeat import KaldifeatFbank, KaldifeatFbankConfig
        from streaming_asr.simulation.fastmss import validate_audio
        cfg = read(run / "config.json")
        if full:
            gate = read(run / "production-completed.json")
            verify_seal(run, gate["files"])
            meetings = [run / m["path"] for m in gate["meetings"]]
        else:
            gate = read(run / "simulation-completed.json")
            verify_seal(run, gate["files"])
            selected = (run / gate["meeting"]).resolve()
            if not selected.is_relative_to((run / "smoke").resolve()):
                raise ValueError("Selected smoke meeting escapes smoke directory")
            meetings = [selected]
        # Isolated runtime metadata for the existing loader. Its model args,
        # source audit, package checks and checkpoint hashes remain unchanged.
        loader = run / f"{name}-loader-{time.time_ns()}"
        loader.mkdir()
        for filename, origin in (("config.json", "evaluation.json"), ("pins.json", "pins.json")):
            write(loader / filename, read(ROOT / "configs/surt_libricss_eval" / origin))
        write(loader / "base-pins.json", read(ROOT / "configs/surt_base/pins.json"))
        sys.path.insert(0, str(ROOT / "scripts/surt_libricss_eval"))
        sys.path.insert(0, str(Path(icefall) / "egs/libricss/SURT/dprnn_zipformer"))
        sys.path.insert(0, str(Path(icefall)))
        from inference import load, decode
        model, params, table = load(loader, Path(icefall), Path(assets))
        if model.training or any(m.training for m in model.modules()):
            raise ValueError("All model modules must be in evaluation mode")
        before = state_digest(model)
        assets_before = {rel: sha256(Path(assets) / rel) for rel in read(ROOT / "configs/surt_base/pins.json")["assets"]}
        extractor = KaldifeatFbank(KaldifeatFbankConfig(device="cuda"))
        folder = run / name
        folder.mkdir(exist_ok=full)
        started = time.monotonic()
        reports = []
        def timeout(signum, frame):
            raise TimeoutError("Per-meeting original SURT decode budget exceeded")
        signal.signal(signal.SIGALRM, timeout)
        for index, path in enumerate(meetings):
            if time.monotonic() - started > cfg["limits"]["inference_seconds"]:
                raise TimeoutError("Full inference wall budget exhausted")
            signal.alarm(cfg["limits"]["per_meeting_seconds"])
            meeting = read(path)
            wave_path = Path(meeting["audio"]["path"])
            if validate_audio(wave_path)["sha256"] != meeting["audio"]["sha256"]:
                raise ValueError("Frozen simulator input changed")
            previous = folder / f"meeting-{index:04d}.json"
            previous_seal = folder / f"meeting-{index:04d}-seal.json"
            if full and previous.exists() and previous_seal.exists():
                verify_seal(run, read(previous_seal)["files"])
                saved = read(previous)
                if saved["input_sha256"] != meeting["audio"]["sha256"]:
                    raise ValueError("Resumed inference input differs")
                reports.append(dict(meeting=saved["meeting"], diagnostics=str(previous.relative_to(run))))
                signal.alarm(0)
                continue
            if previous.exists():
                raise ValueError("Incomplete prior inference result without its seal; preserve evidence")
            wave, rate = sf.read(wave_path, dtype="float32")
            hooks = Hooks(model)
            try:
                with torch.inference_mode():
                    features = extractor.extract(torch.from_numpy(wave).to("cuda"), rate)
                    result = decode(model, params, features)
                    if hooks.encoder is None or hooks.mask is None or not hooks.joint_calls:
                        raise ValueError("Missing encoder/mask/joint diagnostic hook")
                    encoded = hooks.encoder
                    if model.joint_encoder_layer is not None:
                        # Same branch-tying layer and input used in decode();
                        # eval/inference mode, no adaptation or Persian targets.
                        encoded = model.joint_encoder_layer(encoded)
                    ctc_logits = model.ctc_output[1](model.ctc_output[0](encoded))
                    ctc_log_probs = model.ctc_output[2](ctc_logits)
                    mask = hooks.mask.view(1, features.shape[0], 80, 2)
                    if len(result.hyps) != 2 or len(result.timestamps) != 2:
                        raise ValueError("Original SURT did not return two branches")
                    report = dict(meeting=str(path.relative_to(run)), input_sha256=sha256(wave_path),
                        features=tensor_stats(features), encoder=tensor_stats(hooks.encoder),
                        encoder_after_branch_tying=tensor_stats(encoded),
                        encoder_windows=windows(hooks.encoder, 8),
                        mask=tensor_stats(mask), mask_windows=windows(mask, 32),
                        mask_branch_means=[float(mask[..., b].mean()) for b in range(2)],
                        mask_representation="nonnegative ReLU feature multipliers B,T,80,2; not waveform estimates or normalized probabilities",
                        mask_entropy=None, mask_entropy_reason="ReLU masks are not probability distributions",
                        ctc_logits=tensor_stats(ctc_logits), ctc_posterior=posterior_stats(ctc_logits),
                        ctc_log_probs=tensor_stats(ctc_log_probs),
                        transducer_joint_calls=hooks.joint_calls,
                        branches=[dict(branch=b, text="".join(table[i] for i in ids).replace("▁", " ").strip(),
                                       tokens=[int(i) for i in ids], emission_frames=[int(i) for i in frames])
                                  for b, (ids, frames) in enumerate(zip(result.hyps, result.timestamps))],
                        streaming_scope="consecutive tensor windows from original whole-file bounded-context decode; not an incremental-state or live-latency claim",
                        reference_waveform_comparison=None,
                        reference_note="feature masks are not separated waveforms; SI-SDR/SNR against audio references is not mathematically justified",
                        persian_recognition_established=False, persian_losses_computed=False)
                numerical = [report[k] for k in ("features", "encoder", "mask", "ctc_logits", "ctc_log_probs", "encoder_after_branch_tying")]
                numerical += [j["tensor"] for j in hooks.joint_calls]
                if any(s["nan"] or s["inf"] for s in numerical):
                    write(folder / f"meeting-{index:04d}-nonfinite.json", report)
                    raise ValueError("NaN/Inf in acoustic diagnostics")
                if report["encoder"]["zero_ratio"] == 1.0 or any(v <= 0 for v in report["mask_branch_means"]):
                    write(folder / f"meeting-{index:04d}-degenerate.json", report)
                    raise ValueError("Degenerate encoder or entirely inactive mask branch")
                write(folder / f"meeting-{index:04d}.json", report)
                from common import seal
                write(previous_seal, dict(files=seal(run, [previous])))
                reports.append(dict(meeting=report["meeting"], diagnostics=f"{name}/meeting-{index:04d}.json"))
            finally:
                hooks.close()
                signal.alarm(0)
        after = state_digest(model)
        if before != after or assets_before != {rel: sha256(Path(assets) / rel) for rel in assets_before}:
            raise ValueError("Model state/checkpoint/tokenizer changed during inference")
        report = dict(meetings=reports, model_state_sha256_before=before, model_state_sha256_after=after,
                      weights_unchanged=True, assets=assets_before, numerical_failures=0,
                      evaluation_mode=True, inference_mode=True, original_english_tokenizer=True,
                      ctc_and_joint_distinguished=True, elapsed_seconds=time.monotonic() - started,
                      persian_recognition_established=False,
                      incremental_streaming_tested=False)
        write(folder / "report.json", report)
        complete(run, name, report, [p for d in (folder, loader) for p in d.rglob("*") if p.is_file()])
