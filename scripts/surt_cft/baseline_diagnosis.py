"""One read-only EN-clean diagnostic for the abnormal extracted SURT baseline."""

import argparse
from collections import defaultdict
from pathlib import Path
import shutil
import subprocess
import time
import uuid

import torch

from baseline import Frontend, environment, load_official, load_tokenizers, prediction
from baseline_data import hash_file, read, read_rows, require, write
from cft_baseline import Recipe, recognizer_state, strict_load
from cft_metrics import score, aggregate


OFFICIAL_SINGLE = {
    "asset": "exp/zipformer_base.pt",
    "sha256": "4ed42fcc452e23d0ebbf0592de511dadac56283e5dd7eb247d9e662e0943b2d7",
    "bytes": 331620891,
}


def acquire_pretraining(root, cfg, override):
    path = Path(override) if override else root / "official-zipformer-base.pt"
    if not path.is_file():
        require(not override, "OFFICIAL_SINGLE_OVERRIDE is not readable")
        require(shutil.disk_usage(root).free >= OFFICIAL_SINGLE["bytes"] + 2 * 1024**3,
                "Insufficient free space for the optional official control checkpoint")
        partial = root / f"official-zipformer-base-{uuid.uuid4().hex[:8]}.partial"
        url = f'https://huggingface.co/{cfg["model_repo"]}/resolve/{cfg["model_revision"]}/{OFFICIAL_SINGLE["asset"]}'
        print(f"Downloading official single-speaker initialization ({OFFICIAL_SINGLE['bytes']:,} bytes)", flush=True)
        subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--max-time", "1200", "--max-filesize",
                        str(OFFICIAL_SINGLE["bytes"]), "--output", str(partial), url], check=True)
        require(partial.stat().st_size == OFFICIAL_SINGLE["bytes"] and hash_file(partial) == OFFICIAL_SINGLE["sha256"],
                f"Official single-speaker checksum mismatch: {partial.name}")
        partial.rename(path)
    require(path.stat().st_size == OFFICIAL_SINGLE["bytes"] and hash_file(path) == OFFICIAL_SINGLE["sha256"],
            "Official single-speaker checkpoint differs from its pin")
    return path


def checkpoint_contract(model, state):
    expected = model.state_dict()
    return {"missing": sorted(expected.keys() - state.keys()), "unexpected": sorted(state.keys() - expected.keys()),
            "incompatible": {k: {"expected_shape": list(expected[k].shape), "actual_shape": list(state[k].shape),
                                 "expected_dtype": str(expected[k].dtype), "actual_dtype": str(state[k].dtype)}
                             for k in expected.keys() & state.keys()
                             if expected[k].shape != state[k].shape or expected[k].dtype != state[k].dtype}}


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    root, out = args.root, args.out
    cfg = read(args.source / "baseline.json")
    reference = read(root / "baseline-review.json")
    require(reference["status"] == "complete" and reference["config_sha256"] == hash_file(args.source / "baseline.json")
            and reference["data_freeze_id"] == cfg["data_freeze_id"] and not reference["test_scored"]
            and hash_file(root / "PRIVATE-dev.jsonl") == cfg["manifest_sha256"]["PRIVATE-dev.jsonl"],
            "Use the completed pinned Notebook 43 attempt and its Dev manifest")
    # Audit source and runtime using the same factories, preprocessing and scorer as Notebook 43.
    environment(out, args.source, cfg)
    english, _ = load_tokenizers(root, cfg, args.source)
    recipe = Recipe(args.icefall, cfg)
    rows = read_rows(root / "PRIVATE-dev.jsonl")
    indices = [i for i, row in enumerate(rows) if row["group"] == "EN-clean"]
    require(len(indices) == 64 and all(rows[i]["split"] == "dev" and rows[i]["language"] == "en" for i in indices),
            "Unexpected fixed EN-clean panel")
    # The cache indexes refer to the full 256-clip manifest; preserve that ordering.
    features = Frontend().features(args.cache, rows)
    official = load_official(args.checkpoint, cfg)
    single = strict_load(recipe.factory(500, "single"), recognizer_state(official)).cuda().eval()
    full = strict_load(recipe.factory(500, "full"), official).cuda().eval()
    del official
    results = defaultdict(list)
    parity = defaultdict(int)
    private = []

    def batch_search(model, encoder_out, lens):
        return recipe.full_search(model=model, encoder_out=encoder_out, encoder_out_lens=lens)

    def sequential_search(model, encoder_out, lens):
        return [recipe.single_search(model, encoder_out[i:i+1, :int(n)], max_sym_per_frame=1)
                for i, n in enumerate(lens.tolist())]

    def record(label, row, ids):
        ids = [[int(i) for i in branch] for branch in ids]
        text = prediction(english, ids, 500)
        ref, hypotheses, assigned, counts = score(row["text_normalized"], text, "en")
        counts["emitted_tokens"] = sum(len(branch) for branch in ids)
        results[label].append(counts)
        private.append({"label": label, "id": row["id"], "reference": ref, "hypotheses": hypotheses,
                        "assigned_branch": assigned, "token_ids": ids, "counts": counts})

    for number, index in enumerate(indices, 1):
        row = rows[index]
        x = features[index].cuda()
        encoded, lengths = recipe.encode(single, "single", x)
        raw_old = sequential_search(single, encoded, lengths)
        raw_batch = batch_search(single, encoded, lengths)
        record("extracted_raw_sequential", row, raw_old)
        record("extracted_raw_native_batch", row, raw_batch)
        parity["raw_search_exact"] += raw_old == raw_batch
        mask = full.mask_encoder(x).view(1, x.shape[1], 80, 2).unbind(-1)
        separated = torch.cat([x * m for m in mask], dim=0)
        length_in = torch.tensor([x.shape[1], x.shape[1]], device=x.device)
        masked_encoded, masked_lengths = full.encoder(x=separated, x_lens=length_in)
        untied = batch_search(full, masked_encoded, masked_lengths)
        record("official_mask_without_joint_native_batch", row, untied)
        tied_encoded = full.joint_encoder_layer(masked_encoded) if full.joint_encoder_layer is not None else masked_encoded
        tied = batch_search(full, tied_encoded, masked_lengths)
        tied_sequential = sequential_search(full, tied_encoded, masked_lengths)
        record("official_full_native_batch", row, tied)
        record("official_full_sequential", row, tied_sequential)
        parity["full_search_exact"] += tied == tied_sequential
        if number % 8 == 0:
            print(f"Architecture/search control {number}/64 | {time.monotonic()-start:.1f} s", flush=True)
    del single, full
    torch.cuda.empty_cache()
    scores = {label: aggregate(counts) for label, counts in results.items()}
    for original_arch, label in (("single", "extracted_raw_sequential"), ("full", "official_full_native_batch")):
        previous = reference["architectures"][original_arch]["states"]["A0"]["groups"]["EN-clean"]
        current = scores[label]
        require(all(previous[key] == current[key] for key in ("word_errors", "character_errors", "reference_words", "reference_characters", "emitted_tokens")),
                f"Notebook 43 {original_arch} baseline did not reproduce")
    for label, values in scores.items():
        print(f"{label}: WER {values['wer']:.2%} | CER {values['cer']:.2%}", flush=True)
    report = {"status": "architecture_control_complete", "data_freeze_id": cfg["data_freeze_id"],
              "baseline_review_sha256": hash_file(root / "baseline-review.json"), "dev_sha256": cfg["manifest_sha256"]["PRIVATE-dev.jsonl"],
              "official_sha256": cfg["official_sha256"], "source_sha256": hash_file(Path(__file__)),
              "icefall_revision": cfg["icefall_revision"], "tokenizer_sha256": cfg["english_assets_sha256"]["bpe.model"],
              "panel": "EN-clean", "clips": 64, "original_baselines_reproduced": True, "search_parity": dict(parity),
              "scores": scores, "official_single_control": {"status": "not_requested"}, "training_updates": 0, "test_scored": False}
    write(out / "recognizer-diagnosis.json", report)
    write(out / "PRIVATE-recognizer-diagnosis.json", private)
    if args.include_official_single:
        try:
            path = acquire_pretraining(root, cfg, args.official_single_override)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            state = checkpoint["model"]
            require(isinstance(state, dict) and state, "Official checkpoint has no model state")
            prefixed = [key.startswith("module.") for key in state]
            require(not any(prefixed) or all(prefixed), "Mixed official DDP key prefixes")
            state = {key.removeprefix("module."): tensor for key, tensor in state.items()} if all(prefixed) else state
            model = recipe.factory(500, "single")
            contract = checkpoint_contract(model, state)
            report["official_single_control"] = {**OFFICIAL_SINGLE, "status": "incompatible" if any(contract.values()) else "strict_loading",
                                                 "contract": contract, "ddp_prefix_removed": all(prefixed)}
            if not any(contract.values()):
                model = strict_load(model, state).cuda().eval()
                for number, index in enumerate(indices, 1):
                    row = rows[index]
                    encoded, lens = recipe.encode(model, "single", features[index].cuda())
                    record("official_pre_mixture_native_batch", row, batch_search(model, encoded, lens))
                    if number % 8 == 0:
                        print(f"Official pre-mixture checkpoint {number}/64", flush=True)
                values = aggregate(results["official_pre_mixture_native_batch"])
                report["scores"]["official_pre_mixture_native_batch"] = values
                report["official_single_control"]["status"] = "strict_load_and_score_passed"
                print(f"Official pre-mixture: WER {values['wer']:.2%} | CER {values['cer']:.2%}", flush=True)
        except Exception as error:
            report["official_single_control"].update(status="control_failed", error_type=type(error).__name__, reason=str(error))
            write(out / "recognizer-diagnosis.json", report)
            raise
    report["elapsed_seconds"] = time.monotonic()-start
    report["status"] = "complete"
    report["runtime_sha256"] = hash_file(out / "runtime.json")
    write(out / "PRIVATE-recognizer-diagnosis.json", private)
    write(out / "recognizer-diagnosis.json", report)
    print(f"Share only aggregate report: {out / 'recognizer-diagnosis.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "icefall", "checkpoint", "cache", "source"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--include-official-single", action="store_true")
    parser.add_argument("--official-single-override", default="")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
