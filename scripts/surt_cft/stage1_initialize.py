"""Prepare the CFT single-speaker parent from the official pre-mixture checkpoint.

Record corrected zero-update baselines and the corresponding full SURT bridge.
"""

import argparse
import gc
from pathlib import Path
import shutil
import tempfile
import time

import torch

from baseline import Frontend, environment, load_official, load_tokenizers, prediction, subgroups
from baseline_data import hash_file, read, read_rows, require, write
from cft_baseline import Recipe, bit_equal, expand, parity_logits, recognizer_state, strict_load
from cft_metrics import score

DIAGNOSIS_SHA = "477093e19c9359e3a918618e55356d44fd9bbf87c3659b1817732db70d76b605"
BASELINE_SHA = "3eebb7a60a0d0e7fc12eb5d5229926737939ed856212323be9da4b4dc9e8a291"
SINGLE_PIN = {"asset": "exp/zipformer_base.pt", "bytes": 331620891,
              "sha256": "4ed42fcc452e23d0ebbf0592de511dadac56283e5dd7eb247d9e662e0943b2d7"}


def load_single(path, recipe):
    require(path.is_file() and path.stat().st_size == SINGLE_PIN["bytes"] and hash_file(path) == SINGLE_PIN["sha256"],
            "Use the exact official single-speaker checkpoint downloaded by the diagnosis cell")
    # Its exact public checkpoint bytes were SHA-verified before deserialization.
    raw = torch.load(path, map_location="cpu", weights_only=False)
    state = raw["model"]
    require(isinstance(state, dict) and state, "Official single-speaker state is missing")
    ddp = [key.startswith("module.") for key in state]
    require(not any(ddp) or all(ddp), "Mixed official DDP prefixes")
    if all(ddp):
        state = {key.removeprefix("module."): tensor for key, tensor in state.items()}
    strict_load(recipe.factory(500, "single"), state)
    return state


def prepare_checkpoint(path, architecture, state, recipe, cfg):
    metadata = {"architecture": architecture, "vocab_size": cfg["vocab_sizes"]["A0+"],
                "training_updates": 0, "seed": cfg["seed"], "single_parent": SINGLE_PIN,
                "full_surrounding_components_sha256": cfg["official_sha256"] if architecture == "full" else None,
                "data_freeze_id": cfg["data_freeze_id"], "tokenizer_sha256": cfg["tokenizer_sha256"],
                "icefall_revision": cfg["icefall_revision"], "model_args": cfg["model_args"],
                "official_model_revision": cfg["model_revision"], "diagnosis_sha256": DIAGNOSIS_SHA}
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        torch.save({**metadata, "model": state}, stream)
    require(not path.exists(), "Preserve the previous initialization; use a new attempt directory")
    temporary.rename(path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    require({k: v for k, v in loaded.items() if k != "model"} == metadata, "Saved checkpoint metadata differs")
    strict_load(recipe.factory(metadata["vocab_size"], architecture), loaded["model"])
    require(loaded["model"].keys() == state.keys() and all(bit_equal(loaded["model"][k], tensor) for k, tensor in state.items()),
            "Checkpoint reload changed tensor bytes")
    return {"file": path.name, "sha256": hash_file(path), "bytes": path.stat().st_size, "strict_reload": True,
            "state_tensors": len(state), **metadata}


def greedy(recipe, model, encoded, lengths):
    return [[int(token) for token in branch] for branch in recipe.full_search(model=model, encoder_out=encoded, encoder_out_lens=lengths)]


def restricted_greedy(recipe, model, encoded, lengths):
    hook = model.joiner.output_linear.register_forward_hook(lambda module, inputs, output: output[..., :500])
    try:
        return greedy(recipe, model, encoded, lengths)
    finally:
        hook.remove()


@torch.inference_mode()
def evaluate_pair(out, architecture, recipe, states, tokenizers, rows, features, cfg):
    summary, previous_ids, previous_logits = {}, [], {}
    checks = {next(i for i, row in enumerate(rows) if row["group"] == group) for group in cfg["groups"]}
    for variant, state, tokenizer in zip(("S0", "S0+"), states, tokenizers, strict=True):
        size = 500 if variant == "S0" else cfg["vocab_sizes"]["A0+"]
        model = strict_load(recipe.factory(size, architecture), state).cuda().eval()
        details, parity, max_delta = [], 0, 0.0
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        for index, (row, feature) in enumerate(zip(rows, features, strict=True)):
            encoded, lens = recipe.encode(model, architecture, feature.cuda())
            ids = greedy(recipe, model, encoded, lens)
            if index in checks:
                current = parity_logits(model, encoded, lens)
                if variant == "S0":
                    previous_logits[index] = current
                else:
                    require(current.shape == previous_logits[index].shape and torch.allclose(current, previous_logits[index],
                            atol=cfg["decode"]["english_logit_atol"], rtol=cfg["decode"]["english_logit_rtol"]),
                            f"Old English logit parity failed in {architecture} at index {index}")
                    max_delta = max(max_delta, float((current-previous_logits[index]).abs().max()))
            if variant == "S0":
                previous_ids.append(ids)
            else:
                require(restricted_greedy(recipe, model, encoded, lens) == previous_ids[index],
                        f"Restricted English token parity failed in {architecture} at index {index}")
                parity += 1
            texts = prediction(tokenizer, ids, size)
            ref, hypotheses, assigned, counts = score(row["text_normalized"], texts, row["language"])
            counts.update(emitted_tokens=sum(len(b) for b in ids), new_id_emissions=sum(i >= 500 for b in ids for i in b),
                          sos_eos_emissions=sum(b.count(1) for b in ids), unk_emissions=sum(b.count(2) for b in ids))
            details.append({"index": index, "group": row["group"], "id": row["id"], "corpus": row["corpus"],
                            "condition": row["condition"], "prompt_seen_in_train": row["prompt_seen_in_train"],
                            "original_sample_rate": row.get("original_sample_rate"), "reference": ref,
                            "hypotheses": hypotheses, "assigned_branch": assigned, "token_ids": ids, "counts": counts})
            if (index + 1) % 16 == 0:
                print(f"{architecture} {variant} {index+1}/{len(rows)} | {row['group']} | {time.monotonic()-start:.1f} s", flush=True)
        if variant == "S0+":
            require(parity == len(rows), "Incomplete restricted decode check")
        groups, strata = subgroups(details)
        require(set(groups) == set(cfg["groups"]) and all(metrics["clips"] == cfg["dev_per_group"] for metrics in groups.values()),
                "Incomplete corrected Dev panels")
        for group, metrics in groups.items():
            print(f"{architecture} {variant} {group}: WER {metrics['wer']:.2%} | CER {metrics['cer']:.2%}", flush=True)
        private = out / f"PRIVATE-{architecture}-{variant}-predictions.json"
        write(private, details)
        summary[variant] = {"groups": groups, "strata": strata, "private_predictions_sha256": hash_file(private),
                            "seconds": time.monotonic()-start, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
        if variant == "S0+":
            summary[variant].update(restricted_decode_exact_clips=parity, logit_parity_clips=len(checks), max_logit_delta=max_delta)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "icefall", "checkpoint", "single-checkpoint", "diagnosis", "cache", "source"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    root, out = args.root, args.out
    cfg = read(args.source / "baseline.json")
    require(hash_file(args.diagnosis) == DIAGNOSIS_SHA and hash_file(root / "baseline-review.json") == BASELINE_SHA,
            "Use the reviewed Notebook 43 baseline and diagnosis reports")
    diagnosis = read(args.diagnosis)
    prior = read(root / "baseline-review.json")
    require(diagnosis["official_single_control"]["status"] == "strict_load_and_score_passed"
            and diagnosis["official_single_control"]["sha256"] == SINGLE_PIN["sha256"]
            and diagnosis["data_freeze_id"] == cfg["data_freeze_id"] and diagnosis["dev_sha256"] == cfg["manifest_sha256"]["PRIVATE-dev.jsonl"]
            and hash_file(root / "PRIVATE-dev.jsonl") == cfg["manifest_sha256"]["PRIVATE-dev.jsonl"]
            and not diagnosis["test_scored"], "Reviewed baseline contract differs")
    require(len(list(out.iterdir())) <= 1, "Use a fresh attempt directory for this initialization")
    environment(out, args.source, cfg)
    tokenizers = load_tokenizers(root, cfg, args.source)
    recipe = Recipe(args.icefall, cfg)
    single0 = load_single(args.single_checkpoint, recipe)
    official_full = load_official(args.checkpoint, cfg)
    strict_load(recipe.factory(500, "full"), official_full)
    require(recognizer_state(official_full).keys() == single0.keys(), "Pre-mixture recognition parameter keys differ from SURT receiver")
    # A zero-update bridge is an explicit hybrid, retaining only the full SURT-specific components.
    bridge0 = {**official_full, **single0}
    strict_load(recipe.factory(500, "full"), bridge0)
    torch.manual_seed(cfg["seed"])
    bridge_model = recipe.factory(cfg["vocab_sizes"]["A0+"], "full")
    coverage = expand(bridge_model, bridge0, 500, cfg["vocab_sizes"]["A0+"])
    bridge_plus = bridge_model.state_dict()
    single_plus = recognizer_state(bridge_plus)
    strict_load(recipe.factory(cfg["vocab_sizes"]["A0+"], "single"), single_plus)
    require(shutil.disk_usage(out).free > cfg["reserve_gib"] * 1024**3 + 2 * sum(t.numel()*t.element_size() for t in bridge_plus.values()),
            "Insufficient storage for corrected warm-start checkpoints")
    weights = {"single": prepare_checkpoint(out / "stage1-init-single.pt", "single", single_plus, recipe, cfg),
               "bridge_full": prepare_checkpoint(out / "stage1-init-bridge-full.pt", "full", bridge_plus, recipe, cfg)}
    write(out / "stage1-transfer-review.json", {"parents": {"single": SINGLE_PIN, "full_surrounding_components": cfg["official_sha256"]},
          "tensors": coverage, "checkpoints": weights, "old_vocab_size": 500, "new_vocab_size": cfg["vocab_sizes"]["A0+"],
          "all_old_rows_and_independent_tensor_bytes_preserved": True, "training_updates": 0})
    print("Corrected bilingual checkpoints saved and strictly reloaded", flush=True)
    rows = read_rows(root / "PRIVATE-dev.jsonl")
    features = Frontend().features(args.cache, rows)
    single = evaluate_pair(out, "single", recipe, (single0, single_plus), tokenizers, rows, features, cfg)
    expected = diagnosis["scores"]["official_pre_mixture_native_batch"]
    actual = single["S0"]["groups"]["EN-clean"]
    require(all(expected[k] == actual[k] for k in ("word_errors", "character_errors", "reference_words", "reference_characters", "emitted_tokens")),
            "Official pre-mixture EN-clean control did not reproduce")
    write(out / "corrected-single-baseline.json", single)
    bridge = evaluate_pair(out, "full", recipe, (bridge0, bridge_plus), tokenizers, rows, features, cfg)
    table = []
    for group in cfg["groups"]:
        table.append({"group": group, "official_full_A0": prior["architectures"]["full"]["states"]["A0"]["groups"][group],
                      "official_full_A0+": prior["architectures"]["full"]["states"]["A0+"]["groups"][group],
                      "single_S0": single["S0"]["groups"][group], "single_S0+": single["S0+"]["groups"][group],
                      "bridge_full_S0": bridge["S0"]["groups"][group], "bridge_full_S0+": bridge["S0+"]["groups"][group]})
    report = {"status": "complete", "data_freeze_id": cfg["data_freeze_id"], "dev_sha256": cfg["manifest_sha256"]["PRIVATE-dev.jsonl"],
              "tokenizer_sha256": cfg["tokenizer_sha256"], "icefall_revision": cfg["icefall_revision"],
              "original_baseline_sha256": BASELINE_SHA, "diagnosis_sha256": DIAGNOSIS_SHA, "stage1_parent": weights["single"],
              "bridge_checkpoint": weights["bridge_full"], "reference_single_parent_reproduced": True, "table": table,
              "single": single, "bridge": bridge, "official_full_reference_retained": True, "training_updates": 0,
              "test_scored": False, "elapsed_seconds": time.monotonic()-started,
              "stage1_duration_shares": {"EN-clean": 0.4, "EN-noisy": 0.4, "FA-clean": 0.2, "FA-noisy": 0.0},
              "stage1_hours_and_training_updates": None, "transfer_review_sha256": hash_file(out / "stage1-transfer-review.json")}
    write(out / "stage1-init-review.json", report)
    print(f"Share only aggregate report: {out / 'stage1-init-review.json'}", flush=True)


if __name__ == "__main__":
    main()
