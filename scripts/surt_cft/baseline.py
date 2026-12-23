"""Run the official English and bilingual-expanded CFT Dev baselines in Kaggle."""

import argparse
from collections import defaultdict
import ctypes
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

import kaldifeat
import numpy as np
import torch

from baseline_data import hash_file, read, read_rows, write, require
from bilingual_tokenizer import BilingualTokenizer
from cft_baseline import Recipe, bit_equal, expand, recognizer_state, strict_load, parity_logits, masked_decode
from cft_metrics import score, aggregate


def environment(root, source, cfg):
    require(sys.version_info[:3] == (3, 12, 10) and torch.cuda.is_available() and torch.cuda.device_count() == 1
            and torch.version.cuda == "12.1", "Use the pinned Python/CUDA environment with one visible Kaggle GPU")
    ctypes.CDLL("libnvrtc.so.12")
    pins = dict(line.split("==") for line in (source / "requirements-kaggle.txt").read_text().splitlines() if line and not line.startswith("#"))
    actual = {name: version(name) for name in pins}
    require(actual == pins, "Pinned GPU package versions differ")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    result = {"python": sys.version, "versions": actual, "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0), "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
              "precision": "float32", "source_sha256": {p.name: hash_file(p) for p in sorted(source.iterdir()) if p.is_file()}}
    write(root / "runtime.json", result)
    return result


def load_tokenizers(root, cfg, source):
    path = root / "tokenizer"
    require(hash_file(path / "tokenizer.json") == cfg["tokenizer_sha256"], "Tokenizer metadata changed")
    require(hash_file(source / "bilingual_tokenizer.py") == hash_file(path / "bilingual_tokenizer.py"),
            "Embedded wrapper differs from the verified tokenizer artifact")
    bilingual = BilingualTokenizer(path)
    require(bilingual.size == cfg["vocab_sizes"]["A0+"] and bilingual.english_size == cfg["vocab_sizes"]["A0"], "Unexpected global vocabulary size")
    for name, sha in cfg["english_assets_sha256"].items():
        require(hash_file(path / "english" / name) == sha, "Official English assets changed")
    handoff = read(path / "vocab-handoff.json")
    require(handoff["english_base_checkpoint_sha256"] == cfg["official_sha256"]
            and handoff["icefall_revision"] == cfg["icefall_revision"]
            and handoff["model_revision"] == cfg["model_revision"]
            and handoff["new_vocab_size"] == bilingual.size, "Wrong weight handoff contract")
    for row in read_rows(root / "PRIVATE-dev.jsonl"):
        if row["language"] == "en":
            text = row["text_normalized"]
            ids = bilingual.english.encode(text, out_type=int)
            require(bilingual.encode(text, language="en") == ids and bilingual.decode(ids) == bilingual.english.decode(ids),
                    "English tokenizer runtime parity failed")
    return bilingual.english, bilingual


def load_official(path, cfg):
    require(hash_file(path) == cfg["official_sha256"], "Official Base checkpoint digest differs")
    # The published checkpoint has been validated against its exact immutable SHA.
    return torch.load(path, map_location="cpu", weights_only=False)["model"]


def saved_state(path, cfg, variant, architecture):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    require(checkpoint["official_sha256"] == cfg["official_sha256"] and checkpoint["icefall_revision"] == cfg["icefall_revision"]
            and checkpoint["tokenizer_sha256"] == cfg["tokenizer_sha256"]
            and checkpoint["data_freeze_id"] == cfg["data_freeze_id"] and checkpoint["model_args"] == cfg["model_args"]
            and checkpoint["variant"] == variant and checkpoint["architecture"] == architecture
            and checkpoint["vocab_size"] == cfg["vocab_sizes"][variant] and checkpoint["training_updates"] == 0,
            "Checkpoint provenance differs from the CFT baseline")
    return checkpoint["model"]


def save_checkpoint(path, state, cfg, architecture):
    if path.exists():
        saved = saved_state(path, cfg, "A0+", architecture)
        require(saved.keys() == state.keys() and all(bit_equal(saved[k], v) for k, v in state.items()),
                f"Preserved checkpoint differs: {path.name}. Use a fresh RUN_ID.")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        torch.save({"model": state, "official_sha256": cfg["official_sha256"], "icefall_revision": cfg["icefall_revision"],
                    "model_revision": cfg["model_revision"], "data_freeze_id": cfg["data_freeze_id"],
                    "tokenizer_sha256": cfg["tokenizer_sha256"], "model_args": cfg["model_args"],
                    "variant": "A0+", "architecture": architecture, "vocab_size": cfg["vocab_sizes"]["A0+"],
                    "seed": cfg["seed"], "training_updates": 0}, stream)
    tmp.rename(path)


def initialize(root, recipe, official, cfg):
    size0, size1 = cfg["vocab_sizes"]["A0"], cfg["vocab_sizes"]["A0+"]
    strict_load(recipe.factory(size0, "full"), official)
    single0 = strict_load(recipe.factory(size0, "single"), recognizer_state(official))
    single_keys = len(single0.state_dict())
    del single0
    torch.manual_seed(cfg["seed"])
    full = recipe.factory(size1, "full")
    coverage = expand(full, official, size0, size1)
    expanded = full.state_dict()
    require(shutil.disk_usage(root).free > cfg["reserve_gib"]*1024**3 + 2*sum(t.numel()*t.element_size() for t in expanded.values()),
            "Not enough free storage for the two verified expanded checkpoints")
    paths = {name: root / f"A0-plus-{name}.pt" for name in ("full", "single")}
    single = recognizer_state(expanded)
    strict_load(recipe.factory(size1, "single"), single)
    save_checkpoint(paths["full"], expanded, cfg, "full")
    save_checkpoint(paths["single"], single, cfg, "single")
    for name, path in paths.items():
        expected = expanded if name == "full" else single
        restored = saved_state(path, cfg, "A0+", name)
        strict_load(recipe.factory(size1, name), restored)
        require(expected.keys() == restored.keys() and all(bit_equal(expected[k], v) for k, v in restored.items()), "Reloaded tensor bytes differ")
        del restored
    write(root / "transfer-review.json", {"official_sha256": cfg["official_sha256"], "tokenizer_sha256": cfg["tokenizer_sha256"],
          "old_vocab_size": size0, "new_vocab_size": size1, "appended_rows": size1-size0,
          "strict_original_full_and_extracted_single_load": True, "strict_expanded_full_and_single_reload": True,
          "single_state_tensors": single_keys, "full_state_tensors": len(coverage), "tensors": coverage,
          "preserved_parameter_elements": sum(v["preserved_elements"] for v in coverage.values() if v["parameter"]),
          "new_parameter_elements": sum(v["new_elements"] for v in coverage.values() if v["parameter"]),
          "preserved_all_old_parameter_buffer_bytes": True, "new_rows_initialization": "seeded native Icefall factory defaults; no optimizer or training updates",
          "checkpoints": {name: {"file": p.name, "sha256": hash_file(p), "bytes": p.stat().st_size} for name, p in paths.items()}})
    print("Strict reload passed: official and expanded full/single architecture; every old tensor byte preserved", flush=True)


class Frontend:
    def __init__(self):
        opts = kaldifeat.FbankOptions()
        opts.device = torch.device("cpu")
        opts.frame_opts.samp_freq = 16000
        opts.frame_opts.frame_length_ms = 25
        opts.frame_opts.frame_shift_ms = 10
        opts.frame_opts.dither = 0
        opts.frame_opts.snip_edges = False
        opts.mel_opts.num_bins = 80
        opts.mel_opts.high_freq = -400
        self.fbank = kaldifeat.Fbank(opts)
        self.options = str(opts)

    def features(self, cache, rows):
        features = []
        for index, row in enumerate(rows):
            pcm = np.load(cache / f"{index:04d}.npy", allow_pickle=False)
            require(pcm.dtype == np.dtype("<i2") and pcm.shape == (row["num_samples"],)
                    and hashlib.sha256(pcm.tobytes()).hexdigest() == row["eval_waveform_sha256"], "Dev cache changed; rerun input preparation")
            value = self.fbank([torch.from_numpy(pcm.astype(np.float32)/32768.0)])[0]
            require(value.ndim == 2 and value.shape[1] == 80 and value.shape[0] > 0 and value.isfinite().all().item(), "Invalid Fbank")
            features.append(value.unsqueeze(0))
        return features


def prediction(tokenizer, ids, size):
    require(all(0 <= token < size for branch in ids for token in branch), "Decoder emitted invalid ID")
    # A0 and A0+ use the same control-symbol policy. Count any emissions separately.
    return [tokenizer.decode([i for i in branch if i not in (0, 1)]) for branch in ids]


def subgroups(details):
    grouped = defaultdict(list)
    for row in details:
        grouped[row["group"]].append(row["counts"])
    strata = defaultdict(list)
    for row in details:
        strata[(row["group"], "condition", row["condition"])].append(row["counts"])
        strata[(row["group"], "corpus", row["corpus"])].append(row["counts"])
        strata[(row["group"], "prompt", "seen" if row["prompt_seen_in_train"] else "unseen")].append(row["counts"])
        strata[(row["group"], "original_sample_rate", str(row["original_sample_rate"]))].append(row["counts"])
    return {key: aggregate(value) for key, value in grouped.items()}, {"/".join(key): aggregate(value) for key, value in strata.items()}


@torch.inference_mode()
def evaluate(root, recipe, architecture, official, cfg, tokenizers, cache):
    inputs = read(root / "inputs-review.json")
    require(inputs["data_freeze_id"] == cfg["data_freeze_id"] and inputs["waveforms_verified"] == 256
            and hash_file(root / "PRIVATE-dev.jsonl") == cfg["manifest_sha256"]["PRIVATE-dev.jsonl"], "Dev input audit incomplete")
    rows = read_rows(root / "PRIVATE-dev.jsonl")
    frontend = Frontend()
    started = time.monotonic()
    features = frontend.features(cache, rows)
    feature_seconds = time.monotonic()-started
    transfer = read(root / "transfer-review.json")
    ck = transfer["checkpoints"][architecture]
    path = root / ck["file"]
    require(hash_file(path) == ck["sha256"] and transfer["strict_expanded_full_and_single_reload"], "Expanded state is unverified")
    prior, logits = [], {}
    results = {}
    max_delta = 0.0
    parity_count = 0
    # Select one predeclared real Dev input in each group for logit parity.
    checks = {next(i for i, row in enumerate(rows) if row["group"] == group) for group in cfg["groups"]}
    for variant, tokenizer in zip(("A0", "A0+"), tokenizers, strict=True):
        size = cfg["vocab_sizes"][variant]
        state = (official if architecture == "full" else recognizer_state(official)) if variant == "A0" else saved_state(path, cfg, variant, architecture)
        model = strict_load(recipe.factory(size, architecture), state).cuda().eval()
        del state
        torch.cuda.reset_peak_memory_stats()
        details = []
        arm_start = time.monotonic()
        compute_seconds = 0.0
        for index, (row, feature) in enumerate(zip(rows, features, strict=True)):
            x = feature.cuda()
            torch.cuda.synchronize()
            tick = time.perf_counter()
            encoded, lengths = recipe.encode(model, architecture, x)
            ids = recipe.decode(model, architecture, encoded, lengths)
            torch.cuda.synchronize()
            compute_seconds += time.perf_counter()-tick
            if index in checks:
                current = parity_logits(model, encoded, lengths)
                if variant == "A0":
                    logits[index] = current
                else:
                    require(current.shape == logits[index].shape and torch.allclose(current, logits[index],
                            atol=cfg["decode"]["english_logit_atol"], rtol=cfg["decode"]["english_logit_rtol"]),
                            f"English restricted logits differ on Dev index {index}")
                    max_delta = max(max_delta, float((current-logits[index]).abs().max()))
            if variant == "A0+":
                restricted = masked_decode(recipe, model, architecture, encoded, lengths)
                require(restricted == prior[index], f"English-restricted decode parity failed at Dev index {index}")
                parity_count += 1
            else:
                prior.append(ids)
            texts = prediction(tokenizer, ids, size)
            ref, hyps, assignment, counts = score(row["text_normalized"], texts, row["language"])
            counts.update(emitted_tokens=sum(len(branch) for branch in ids), sos_eos_emissions=sum(branch.count(1) for branch in ids),
                          unk_emissions=sum(branch.count(2) for branch in ids), new_id_emissions=sum(i >= 500 for branch in ids for i in branch))
            details.append({"index": index, "id": row["id"], "group": row["group"], "corpus": row["corpus"], "condition": row["condition"],
                            "prompt_seen_in_train": row["prompt_seen_in_train"], "language": row["language"],
                            "original_sample_rate": row.get("original_sample_rate"), "num_samples": row["num_samples"],
                            "reference_sha256": row["reference_sha256"], "waveform_sha256": row["eval_waveform_sha256"],
                            "reference": ref, "raw_hypotheses": texts, "hypotheses": hyps, "assigned_branch": assignment,
                            "token_ids": ids, "counts": counts})
            if (index+1) % 8 == 0:
                done = index+1
                print(f"{architecture} {variant} [{int(done/len(rows)*20)*'#':<20}] {done}/{len(rows)} | {row['group']} | {time.monotonic()-arm_start:.1f} s", flush=True)
        groups, strata = subgroups(details)
        require(set(groups) == set(cfg["groups"]) and all(g["clips"] == cfg["dev_per_group"] for g in groups.values()), "Incomplete panel scores")
        name = "A0-plus" if variant == "A0+" else "A0"
        private = root / f"PRIVATE-{architecture}-{name}-predictions.json"
        require(not private.exists(), f"Existing private predictions: {private.name}. Use a new RUN_ID for a fresh evaluation.")
        write(private, details)
        results[variant] = {"groups": groups, "strata": strata, "private_predictions_sha256": hash_file(private),
                            "checkpoint_sha256": cfg["official_sha256"] if variant == "A0" else ck["sha256"],
                            "elapsed_seconds": time.monotonic()-arm_start, "primary_compute_seconds": compute_seconds,
                            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
        for group, metrics in groups.items():
            print(f"{architecture} {variant} {group}: WER {metrics['wer']:.2%} | CER {metrics['cer']:.2%}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    require(parity_count == len(rows), "Incomplete restricted decode parity")
    write(root / f"{architecture}-baseline.json", {"architecture": architecture, "data_freeze_id": cfg["data_freeze_id"],
          "dev_sha256": cfg["manifest_sha256"]["PRIVATE-dev.jsonl"], "tokenizer_sha256": cfg["tokenizer_sha256"],
          "feature_options": frontend.options, "feature_seconds": feature_seconds, "states": results,
          "english_logit_max_abs_delta": max_delta, "english_logit_parity_clips": len(checks),
          "english_restricted_decode_exact_clips": parity_count, "test_scored": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("initialize", "single", "full", "report"), required=True)
    for key in ("root", "icefall", "checkpoint", "cache", "source"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(args.source / "baseline.json")
    root = args.root
    if args.action == "report":
        reports = {name: read(root / f"{name}-baseline.json") for name in ("single", "full")}
        for name, report in reports.items():
            require(report["architecture"] == name and report["data_freeze_id"] == cfg["data_freeze_id"]
                    and report["dev_sha256"] == cfg["manifest_sha256"]["PRIVATE-dev.jsonl"]
                    and report["tokenizer_sha256"] == cfg["tokenizer_sha256"] and not report["test_scored"]
                    and report["english_restricted_decode_exact_clips"] == 256, "Incomplete or mismatched architecture baseline")
        for group in cfg["groups"]:
            for unit in ("reference_words", "reference_characters"):
                require(reports["single"]["states"]["A0"]["groups"][group][unit]
                        == reports["full"]["states"]["A0"]["groups"][group][unit], "Architecture reference counts differ")
        table = []
        for name, report in reports.items():
            for group in cfg["groups"]:
                a, b = [report["states"][variant]["groups"][group] for variant in ("A0", "A0+")]
                require(a["clips"] == b["clips"] == 64 and a["reference_words"] == b["reference_words"]
                        and a["reference_characters"] == b["reference_characters"], "Paired panel denominators differ")
                table.append({"architecture": name, "group": group, "A0": a, "A0+": b,
                              "delta_wer_pp": 100*(b["wer"]-a["wer"]), "delta_cer_pp": 100*(b["cer"]-a["cer"])})
        write(root / "baseline-review.json", {"status": "complete", "data_freeze_id": cfg["data_freeze_id"],
              "config_sha256": hash_file(args.source / "baseline.json"), "dev_sha256": cfg["manifest_sha256"]["PRIVATE-dev.jsonl"],
              "official_sha256": cfg["official_sha256"], "tokenizer_sha256": cfg["tokenizer_sha256"], "icefall_revision": cfg["icefall_revision"],
              "decode": cfg["decode"], "training_updates": 0, "test_scored": False, "table": table, "architectures": reports,
              "scorer": "FA NFC/Yeh/Kaf + whitespace, EN NFKC/uppercase + punctuation except apostrophes/UNK; CER excludes whitespace; two-branch reference assignment by WER with unmatched output insertions; ties choose branch 0",
              "scope": "Fixed single-speaker Dev panels; no multi-speaker or live-streaming metric", "runtime": read(root / "runtime.json"),
              "transfer_review_sha256": hash_file(root / "transfer-review.json")})
        print("Architecture | Group | A0 WER/CER | A0+ WER/CER", flush=True)
        for row in table:
            print(f"{row['architecture']} | {row['group']} | {row['A0']['wer']:.2%}/{row['A0']['cer']:.2%} | {row['A0+']['wer']:.2%}/{row['A0+']['cer']:.2%}", flush=True)
        return
    require((root / "inputs-review.json").is_file(), "Complete the verified Dev input preparation first")
    environment(root, args.source, cfg)
    tokenizers = load_tokenizers(root, cfg, args.source)
    recipe = Recipe(args.icefall, cfg)
    if args.action in ("single", "full"):
        result = root / f"{args.action}-baseline.json"
        if result.exists():
            completed = read(result)
            require(completed["data_freeze_id"] == cfg["data_freeze_id"]
                    and completed["tokenizer_sha256"] == cfg["tokenizer_sha256"]
                    and completed["dev_sha256"] == cfg["manifest_sha256"]["PRIVATE-dev.jsonl"],
                    "Completed evaluation belongs to another configuration")
            for variant, name in (("A0", "A0"), ("A0+", "A0-plus")):
                require(hash_file(root / f"PRIVATE-{args.action}-{name}-predictions.json")
                        == completed["states"][variant]["private_predictions_sha256"], "Saved predictions differ")
            print(f"Completed evaluation retained: {result}", flush=True)
            return
        require(not any(root.glob(f"PRIVATE-{args.action}-*-predictions.json")), "Incomplete evaluation retained; use a fresh RUN_ID")
    official = load_official(args.checkpoint, cfg)
    if args.action == "initialize":
        initialize(root, recipe, official, cfg)
    else:
        evaluate(root, recipe, args.action, official, cfg, tokenizers, args.cache)


if __name__ == "__main__":
    main()
