"""Compare two output text mappings of the official, frozen SURT Base checkpoint."""

import argparse
from collections import Counter
import hashlib
import io
from itertools import chain
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import zipfile

from surt_libricss_eval.eval_common import ROOT, kaggle_only, read, sha256, write


CONFIG = ROOT / "configs/surt_tokenizer_swap/phase2.json"
PHASE1_RUNS = Path("/kaggle/working/persian-acoustic-phase1/runs")
KAGGLE_INPUT = Path("/kaggle/input")
PHASE1_LOADER_FILES = {
    "config.json": "configs/surt_libricss_eval/evaluation.json",
    "pins.json": "configs/surt_libricss_eval/pins.json",
    "base-pins.json": "configs/surt_base/pins.json",
}


def verify_file(path, expected):
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Missing file or SHA-256 mismatch: {path}")


def stage_tokenizer(source, run, cfg):
    files = cfg["sha256"]
    if source.is_dir():
        layouts = (source, source / "tokenizer", source / "persian-surt-tokenizer/tokenizer")
        folder = next((path for path in layouts if all((path / name).is_file() for name in files)), None)
        if folder is None:
            raise ValueError(f"Cannot locate audited tokenizer files under {source}")
        assets = {name: (folder / name).read_bytes() for name in files}
    else:
        with zipfile.ZipFile(source) as bundle:
            assets = {}
            for name in files:
                member = bundle.getinfo(f"persian-surt-tokenizer/tokenizer/{name}")
                if member.file_size > 1024 * 1024:
                    raise ValueError("Persian tokenizer ZIP entry exceeds size bound")
                assets[name] = bundle.read(member)
    if any(hashlib.sha256(data).hexdigest() != files[name] for name, data in assets.items()):
        raise ValueError("Persian tokenizer files differ from the audited build")
    target = run / "lang_bpe_500_fa"
    target.mkdir()
    for name, data in assets.items():
        with (target / name).open("xb") as stream:
            stream.write(data)
    return target


def read_tokenizers(persian, english, cfg):
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as pb

    processors = [spm.SentencePieceProcessor(model_file=str(path / "bpe.model"))
                  for path in (english, persian)]
    vocabularies = []
    for sp in processors:
        pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
        if (len(pieces) != cfg["vocabulary"] or len(set(pieces)) != len(pieces)
                or any(pieces[i] != piece for piece, i in cfg["special_ids"].items())
                or sp.unk_id() != cfg["special_ids"]["<unk>"]):
            raise ValueError("SentencePiece vocabulary or special IDs differ from the experiment contract")
        vocabularies.append(pieces)
    fa = processors[1]
    proto = pb.ModelProto.FromString(fa.serialized_model_proto())
    special_types = pb.ModelProto.SentencePiece
    if (proto.trainer_spec.model_type != pb.TrainerSpec.BPE
            or proto.normalizer_spec.name != "identity"
            or fa.bos_id() != -1 or fa.eos_id() != -1 or fa.pad_id() != -1
            or [piece.type for piece in proto.pieces[:3]]
            != [special_types.USER_DEFINED, special_types.USER_DEFINED, special_types.UNKNOWN]):
        raise ValueError("Persian BPE type or special piece types differ from the audited build")
    expected_table = "".join(f"{piece} {i}\n" for i, piece in enumerate(vocabularies[1]))
    if (persian / "tokens.txt").read_text(encoding="utf-8") != expected_table:
        raise ValueError("Persian tokens.txt differs from bpe.model")
    differences = sum(old != new for old, new in zip(*vocabularies, strict=True))
    return (*processors, differences, spm.__version__)


def freeze_smoke(source, cfg, run):
    smoke = cfg["smoke"]
    relative = Path(smoke["relative_wav"])
    if source is None:
        candidates = chain(
            (PHASE1_RUNS / cfg["phase1_run"] / relative, PHASE1_RUNS / smoke["source_run"] / relative),
            PHASE1_RUNS.glob(f"*/smoke/attempt-*/{relative.name}"),
            KAGGLE_INPUT.rglob(relative.name),
        )
    elif source.is_dir():
        candidates = [source / relative, *sorted(source.rglob(relative.name))]
    elif source.suffix.lower() != ".zip":
        verify_file(source, smoke["sha256"])
        return dict(id="smoke", path=str(source.resolve()), **smoke)
    else:
        candidates = []

    for path in candidates:
        if path.is_file() and path.stat().st_size == smoke["bytes"] and sha256(path) == smoke["sha256"]:
            return dict(id="smoke", path=str(path.resolve()), **smoke)

    if source is None:
        archives = [
            *sorted(PHASE1_RUNS.glob("*/review-PRIVATE-*.zip")),
            *sorted(KAGGLE_INPUT.rglob("review-PRIVATE-*.zip")),
        ]
    elif source.is_dir():
        archives = sorted(source.rglob("review-PRIVATE-*.zip"))
    else:
        archives = [source]
    member = relative.as_posix()
    for archive in archives:
        try:
            with zipfile.ZipFile(archive) as bundle:
                entry = bundle.getinfo(member)
                if entry.file_size != smoke["bytes"]:
                    continue
                with bundle.open(entry) as stream:
                    audio = stream.read(smoke["bytes"] + 1)
        except (KeyError, OSError, RuntimeError, zipfile.BadZipFile) as error:
            print(f"Skipped smoke archive {archive}: {type(error).__name__}", flush=True)
            continue
        if hashlib.sha256(audio).hexdigest() != smoke["sha256"]:
            continue
        restored = run / "phase1-smoke.wav"
        with restored.open("xb") as stream:
            stream.write(audio)
        return dict(id="smoke", path=str(restored.resolve()), source_archive=str(archive.resolve()),
                    archive_member=member, **smoke)

    searched = str(source) if source is not None else f"{PHASE1_RUNS} and {KAGGLE_INPUT}"
    raise ValueError(
        f"Original Phase 1 smoke WAV (SHA-256 {smoke['sha256']}) absent from {searched}. "
        "Set AUDIO_SOURCE to the original input.wav or the Phase 1 review ZIP."
    )


def freeze_audio(scope, source, cfg, run):
    """Resolve the same sealed inputs from the original run or a private mount."""
    if scope == "smoke":
        return [freeze_smoke(source, cfg, run)]

    source = source or (PHASE1_RUNS / cfg["phase1_run"])
    receipt = source / "production-completed.json"
    verify_file(receipt, cfg["production"]["receipt_sha256"])
    production = read(receipt)
    items = production["meetings"]
    if (production["status"] != "passed" or len(items) != cfg["production"]["meetings"]
            or len({item["path"] for item in items}) != len(items)):
        raise ValueError("Expected the complete, ordered Phase 1 production seal")
    meetings = []
    for index, item in enumerate(items):
        manifest = Path(item["path"])
        relative = manifest.with_name("input.wav")
        path = source / relative
        digest = production["files"][relative.as_posix()]
        verify_file(path, digest)
        meetings.append(dict(
            id=f"meeting-{index:04d}", path=str(path.resolve()), relative_wav=relative.as_posix(),
            phase1_meeting=manifest.as_posix(), sha256=digest, seconds=item["actual"]["mixture_seconds"],
            target_word_overlap=item["target"], observed_word_overlap=item["actual"]["overlap_timeline_ratio"],
        ))
    return meetings


def aggregate_logits(tensors, tensor_stats):
    import torch

    combined = torch.cat([item.flatten(0, -2) for item in tensors])
    stats = tensor_stats(combined)
    if stats["nan"] or stats["inf"] or stats["zero_ratio"] == 1.0:
        raise ValueError(f"Nonfinite or all-zero logits: {stats}")
    blank_mean = float(combined.softmax(dim=-1)[:, 0].mean())
    return dict(**stats, blank_mean=blank_mean)


def run_forward(model, params, features, decode, diagnostics):
    class Capture(diagnostics.Hooks):
        def joint_hook(self, module, args, output):
            self.joint_calls.append(output.detach())

    hooks = Capture(model)
    try:
        result = decode(model, params, features)
        if hooks.encoder is None or hooks.mask is None or not hooks.joint_calls:
            raise RuntimeError("Missing Phase 1 encoder, mask or joiner diagnostics")
        encoder_stats = diagnostics.tensor_stats(hooks.encoder)
        mask_stats = diagnostics.tensor_stats(hooks.mask)
        mask_means = hooks.mask.reshape(-1, 2).mean(dim=0).tolist()
        if (encoder_stats["nan"] or encoder_stats["inf"] or encoder_stats["zero_ratio"] == 1
                or mask_stats["nan"] or mask_stats["inf"] or any(mean <= 0 for mean in mask_means)):
            raise ValueError("Nonfinite or degenerate acoustic path")
        encoded = hooks.encoder
        if model.joint_encoder_layer is not None:
            encoded = model.joint_encoder_layer(encoded)
        ctc_logits = model.ctc_output[1](model.ctc_output[0](encoded))
        if len(result.hyps) != 2 or len(result.timestamps) != 2 or ctc_logits.shape[0] != 2:
            raise ValueError("Expected exactly two SURT branches")
        branches = [(list(map(int, ids)), list(map(int, frames)))
                    for ids, frames in zip(result.hyps, result.timestamps, strict=True)]
        if any(len(ids) != len(frames) or any(not 0 <= i < params.vocab_size for i in ids)
               for ids, frames in branches):
            raise ValueError("Invalid emitted token IDs or emission frames")
        return dict(branches=branches, ctc=[ctc_logits], joiner=hooks.joint_calls,
                    encoder=encoder_stats, mask_branch_means=mask_means)
    finally:
        hooks.close()


def difference(left, right):
    if len(left) != len(right) or any(a.shape != b.shape for a, b in zip(left, right)):
        return dict(aligned=False, max_abs=None, argmax_changed_rows=None, compared_rows=None)
    if any(not item.isfinite().all() for item in right):
        return dict(aligned=True, max_abs=None, argmax_changed_rows=None, compared_rows=None)
    return dict(
        aligned=True, max_abs=max(float((a - b).abs().max()) for a, b in zip(left, right)),
        argmax_changed_rows=sum(int((a.argmax(-1) != b.argmax(-1)).sum()) for a, b in zip(left, right)),
        compared_rows=sum(a.numel() // a.shape[-1] for a in left),
    )


def compare_repeats(first, english_repeat, persian_repeat):
    baseline = {head: difference(first[head], english_repeat[head]) for head in ("ctc", "joiner")}
    comparison = {head: difference(first[head], persian_repeat[head]) for head in ("ctc", "joiner")}
    same = first["branches"] == english_repeat["branches"] == persian_repeat["branches"]
    passed = same and all(
        a["aligned"] and b["aligned"] and a["max_abs"] is not None and b["max_abs"] is not None
        and b["max_abs"] <= a["max_abs"] and b["argmax_changed_rows"] <= a["argmax_changed_rows"]
        for a, b in ((baseline[head], comparison[head]) for head in baseline)
    )
    return dict(baseline_repeat=baseline, english_vs_persian=comparison,
                token_ids_and_frames_equal=same, passed=passed)


def compare_meeting(item, model, params, english, persian, extractor, decode, diagnostics, repeat):
    import numpy as np
    import soundfile as sf
    import torch

    wave_path = Path(item["path"])
    audio = wave_path.read_bytes()
    if hashlib.sha256(audio).hexdigest() != item["sha256"]:
        raise ValueError(f"Mixture changed after input preflight: {item['id']}")
    wave, rate = sf.read(io.BytesIO(audio), dtype="float32")
    if (rate != 16000 or wave.ndim != 1 or not np.isfinite(wave).all()
            or len(wave) != round(rate * item["seconds"]) or not 0 < float(np.abs(wave).max()) < 1):
        raise ValueError(f"Mixture differs from the Phase 1 audio contract: {item['id']}")
    features = extractor.extract(torch.from_numpy(wave).to("cuda"), rate)
    first = run_forward(model, params, features, decode, diagnostics)
    logits = {head: aggregate_logits(first[head], diagnostics.tensor_stats) for head in ("ctc", "joiner")}
    logits["ctc"]["branches"] = [
        dict(branch=index, **aggregate_logits([branch], diagnostics.tensor_stats))
        for index, branch in enumerate(first["ctc"][0])
    ]
    repeats = None
    if repeat:
        english_repeat = run_forward(model, params, features, decode, diagnostics)
        persian_repeat = run_forward(model, params, features, decode, diagnostics)
        repeats = compare_repeats(first, english_repeat, persian_repeat)
        repeats["persian_displays_from_independent_forward"] = [
            persian.decode(ids) for ids, _ in persian_repeat["branches"]
        ]
    branches = []
    for index, (ids, frames) in enumerate(first["branches"]):
        english_text = english.decode(ids)
        persian_text = persian.decode(ids)
        branches.append(dict(
            branch=index, token_ids=ids, emission_frames=frames,
            english_text=english_text, persian_display=persian_text,
            text_changed=english_text != persian_text,
        ))
    return dict(
        **item, feature_sha256=hashlib.sha256(features.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
        feature_shape=list(features.shape), logits=logits, branches=branches,
        joiner_forward_calls=len(first["joiner"]), independent_repeat=repeats,
        encoder=first["encoder"], mask_branch_means=first["mask_branch_means"],
    )


def evaluate(args):
    run = args.run.resolve()
    if subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Use the clean checkout of the exact user-pushed project SHA")
    target = run / "meetings"
    cfg = read(CONFIG)
    meetings = freeze_audio(args.scope, args.audio_source, cfg, run)
    tokenizer = stage_tokenizer(args.persian_tokenizer, run, cfg["persian_tokenizer"])
    for filename, origin in PHASE1_LOADER_FILES.items():
        shutil.copyfile(ROOT / origin, run / filename)
    input_binding = dict(
        scope=args.scope, phase1_run=cfg["phase1_run"], phase1_project_commit=cfg["phase1_project_commit"],
        selection_receipt_sha256=cfg["production"]["receipt_sha256"] if args.scope == "full" else None,
        project_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        input_config_sha256=sha256(CONFIG), driver_sha256=sha256(Path(__file__)),
        decode_config_sha256=sha256(run / "config.json"), independent_repeat=args.repeat, ordered_meetings=meetings,
        persian_tokenizer=cfg["persian_tokenizer"], english_assets=read(run / "base-pins.json")["assets"],
        command=sys.argv,
    )
    write(run / "input-binding.json", input_binding)
    print(f"Frozen inputs verified: {len(meetings)} meeting(s); scope={args.scope}", flush=True)

    eval_scripts = ROOT / "scripts/surt_libricss_eval"
    sys.path[:0] = [str(ROOT / "scripts/persian_acoustic"), str(eval_scripts),
                    str(args.icefall / "egs/libricss/SURT/dprnn_zipformer"), str(args.icefall)]
    import torch
    from lhotse.features.kaldifeat import KaldifeatFbank, KaldifeatFbankConfig
    import diagnostics
    from inference import decode, load, timeout_handler

    verify_file(args.english_assets / "data/lang_bpe_500/bpe.model",
                input_binding["english_assets"]["data/lang_bpe_500/bpe.model"])
    english, persian, differences, sp_version = read_tokenizers(
        tokenizer, args.english_assets / "data/lang_bpe_500", cfg["persian_tokenizer"]
    )
    model, params, _ = load(run, args.icefall, args.english_assets)
    before = diagnostics.state_digest(model)
    if before != cfg["phase1_model_state_sha256"] or any(m.training for m in model.modules()):
        raise ValueError("Loaded state or evaluation mode differs from Phase 1")
    extractor = KaldifeatFbank(KaldifeatFbankConfig(device="cuda"))
    limits = read(ROOT / "configs/persian_acoustic/phase1.json")["limits"]
    elapsed_start = time.monotonic()
    signal.signal(signal.SIGALRM, timeout_handler)
    group_counts = Counter()
    changed = empty = 0
    with torch.inference_mode():
        for index, item in enumerate(meetings, 1):
            remaining = limits["inference_seconds"] - int(time.monotonic() - elapsed_start)
            if remaining <= 0:
                raise TimeoutError("Phase 1 inference-loop time budget exhausted")
            signal.alarm(min(remaining, limits["per_meeting_seconds"]))
            try:
                row = compare_meeting(
                    item, model, params, english, persian, extractor, decode, diagnostics, args.repeat
                )
            finally:
                signal.alarm(0)
            write(target / f"{item['id']}.json", row)
            if row["independent_repeat"] is not None and not row["independent_repeat"]["passed"]:
                raise ValueError(f"Independent repeat exceeded English baseline variation: {item['id']}")
            group_counts[item["target_word_overlap"]] += 1
            changed += sum(branch["text_changed"] for branch in row["branches"])
            empty += sum(not branch["token_ids"] for branch in row["branches"])
            print(f"{index}/{len(meetings)} {item['id']}: finite CTC/joiner; "
                  f"emissions={[len(b['token_ids']) for b in row['branches']]}", flush=True)
    after = diagnostics.state_digest(model)
    if after != before:
        raise ValueError("Model state changed during inference")
    for name, digest in cfg["persian_tokenizer"]["sha256"].items():
        verify_file(tokenizer / name, digest)
    for name, digest in input_binding["english_assets"].items():
        verify_file(args.english_assets / name, digest)
    write(run / "report.json", dict(
        status="passed", scope=args.scope, completed_meetings=len(meetings),
        mixture_seconds=sum(item["seconds"] for item in meetings), meetings_by_target_overlap=dict(group_counts),
        inference_passes_per_meeting=3 if args.repeat else 1, changed_branch_displays=changed,
        empty_token_branches=empty, vocabulary_size=params.vocab_size, different_piece_ids=differences,
        sentencepiece_version=sp_version, model_state_before=before, model_state_after=after,
        elapsed_inference_loop_seconds=time.monotonic() - elapsed_start,
        comparisons="The two displayed strings share one sequence of IDs, frames and logits.",
        independent_repeat_reported=args.repeat, training=False, prefix_injection=False,
        persian_recognition_measured=False,
    ))
    print(f"PASS: {len(meetings)} meeting(s), {differences}/{params.vocab_size} IDs have a different piece")


def archive(run):
    kaggle_only()
    paths = sorted(run.glob("*.json")) + sorted((run / "meetings").glob("*.json"))
    target = run.parent / f"{run.name}-PRIVATE-review.zip"
    index = {str(path.relative_to(run)): sha256(path) for path in paths}
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in paths:
            bundle.write(path, path.relative_to(run))
        bundle.writestr("review-index.json", json.dumps(index, indent=2) + "\n")
    print(f"Private review ZIP: {target}; sha256={sha256(target)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare")
    for option in ("run", "persian-tokenizer", "icefall", "english-assets"):
        compare.add_argument(f"--{option}", type=Path, required=True)
    compare.add_argument("--audio-source", type=Path, help="Override discovery of the original Phase 1 input")
    compare.add_argument("--scope", choices=("smoke", "full"), required=True)
    compare.add_argument("--repeat", action="store_true", help="Compare three independent smoke forwards")
    probe = commands.add_parser("check-input", help="Verify the original smoke WAV before model setup")
    probe.add_argument("--run", type=Path, required=True)
    probe.add_argument("--audio-source", type=Path)
    package = commands.add_parser("archive")
    package.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "archive":
        archive(args.run)
    elif args.command == "check-input":
        kaggle_only()
        meeting = freeze_smoke(args.audio_source, read(CONFIG), args.run)
        write(args.run / "smoke-input.json", meeting)
        print(f"Verified smoke WAV: {meeting['path']}")
        if "source_archive" in meeting:
            print(f"Phase 1 review ZIP: {meeting['source_archive']}")
    elif args.repeat and args.scope != "smoke":
        parser.error("--repeat is limited to the smoke comparison")
    else:
        kaggle_only()
        run = args.run.resolve()
        if not run.is_relative_to(Path("/kaggle/working")) or any(run.iterdir()):
            raise RuntimeError("Comparison requires a fresh, empty attempt directory under /kaggle/working")
        (run / "meetings").mkdir()
        try:
            evaluate(args)
        except Exception as error:
            write(run / "failure.json", dict(status="failed", error_type=type(error).__name__, reason=str(error)))
            raise


if __name__ == "__main__":
    main()
