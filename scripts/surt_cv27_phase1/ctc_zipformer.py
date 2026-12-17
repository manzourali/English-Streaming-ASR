"""One controlled change to the CV27 CTC experiment: the pre-mixture LibriSpeech encoder."""
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

from phase_common import BASE, read, sha, verify, write
from recognition import contract, strict


SOURCE = "librispeech_zipformer_base"
REPORT = "ctc-zipformer.json"


def policy_for(args, pins):
    spec = read(args.zipformer_policy)
    if (spec["model_repo"] != BASE["model_repo"] or spec["model_revision"] != BASE["model_revision"]
            or spec["asset"] != "exp/zipformer_base.pt" or spec["state_key"] != "model"):
        raise ValueError("The single-speaker checkpoint must match the pinned official repository and revision")
    ref = spec["reference"]
    verify(args.policy, ref["control_policy_sha256"])
    if (ref["initial_encoder_sha256"] != pins["warm_start_sha256"]
            or any(ref[k] != pins[k] for k in ("train_subset_sha256", "validation_sha256"))):
        raise ValueError("Pilot input does not match the reviewed CTC baseline")
    return spec


def acquire(args, spec):
    def checked(path):
        if not path.is_file() or path.stat().st_size != spec["bytes"]:
            raise ValueError(f"Expected {spec['bytes']} bytes in {path}")
        return verify(path, spec["sha256"])

    if args.start is not None:
        return checked(args.start), "provided"
    cache = args.icefall.parent / "cache" / "zipformer_base.pt"
    if cache.exists():
        return checked(cache), "cache"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache.parent).free < spec["bytes"] + read(args.policy)["min_free_bytes"]:
        raise OSError("Insufficient disk for Zipformer Base and checkpoint reserve")
    url = f"https://huggingface.co/{spec['model_repo']}/resolve/{spec['model_revision']}/{spec['asset']}"
    print(f"Downloading {spec['asset']} ({spec['bytes']:,} bytes) to the Kaggle cache", flush=True)
    # A failed transfer cannot replace a known-good checkpoint or publish a partial file.
    with tempfile.NamedTemporaryFile(dir=cache.parent, prefix=".zipformer-", suffix=".partial") as f:
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
                        "--proto-redir", "=https", "--retry", "2", "--max-time", "1200",
                        "--max-filesize", str(spec["bytes"]), "--output", f.name, url], check=True)
        os.link(checked(Path(f.name)), cache)
    return cache, "download"


def load_encoder(args, recipe, spec):
    audit = dict(asset=spec["asset"], revision=spec["model_revision"], expected_sha256=spec["sha256"],
                 state_key=spec["state_key"], status="incomplete", strict_encoder_reload=False)
    try:
        path, origin = acquire(args, spec)
        audit.update(origin=origin, size=path.stat().st_size, sha256_verified=True)
        # Only the official SHA-verified Icefall training checkpoint is deserialized here.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint[spec["state_key"]]
        if not isinstance(state, dict) or not state:
            raise ValueError("Expected the Icefall model state dictionary")
        prefixed = [key.startswith("module.") for key in state]
        if any(prefixed) and not all(prefixed):
            raise ValueError("Mixed DDP prefixes in the official model state")
        if all(prefixed):
            state = {k.removeprefix("module."): v for k, v in state.items()}
        encoder = {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}
        target = recipe.single().encoder
        diff = contract(encoder, target.state_dict())
        audit.update(ddp_prefix_removed=all(prefixed), encoder_tensors=len(encoder), differences=diff,
                     skipped_groups=dict(Counter(k.split(".")[0] for k in state if not k.startswith("encoder."))))
        if any(diff.values()) or len(encoder) != spec["expected_encoder_tensors"]:
            raise ValueError("Zipformer encoder differs from Base. Review zipformer-import.json before training.")
        strict(target, encoder)
        audit.update(status="complete", strict_encoder_reload=True,
                     encoder_elements=sum(v.numel() for v in encoder.values()),
                     transferred_parameters={k: p.numel() for k, p in target.named_parameters()},
                     ctc_head="fresh", optimizer="fresh", english_vocabulary_rows_transferred=0)
        print(f"Verified {spec['asset']} | {len(encoder)} encoder tensors | strict load OK", flush=True)
        return encoder, {k: v for k, v in audit.items() if k != "transferred_parameters"}
    except Exception as exc:
        audit["failure_type"] = type(exc).__name__
        print(f"Import stopped. Review {args.out / 'zipformer-import.json'} and the cell log.", flush=True)
        raise
    finally:
        write(args.out / "zipformer-import.json", audit)


def comparison(validation, baseline):
    if any(validation[k] != baseline[k] for k in ("reference_words", "reference_characters")):
        raise ValueError("Reference denominators differ from the original CTC validation set")
    a, b = validation["ctc_reference_pairs"], baseline["ctc_reference_pairs"]
    if a["pairs"] != b["pairs"]:
        raise ValueError("Swapped-reference pair counts differ between CTC controls")
    return dict(word_errors_reduction=baseline["word_errors"] - validation["word_errors"],
                character_errors_reduction=baseline["character_errors"] - validation["character_errors"],
                correct_pair_wins_change=a["correct_lower"] - b["correct_lower"],
                distinct_output_change=validation["distinct_normalized_outputs"] - baseline["distinct_normalized_outputs"],
                multi_token_change=validation["multi_token_utterances"] - baseline["multi_token_utterances"],
                most_common_count_reduction=baseline["most_common_output_count"] - validation["most_common_output_count"])


def add_comparison(report, best):
    ref = report["zipformer_policy"]["reference"]
    values = ref["validation_by_step"]
    report["matched_step_comparisons"] = {
        str(e["step"]): comparison(e["validation"], values[str(e["step"])]) for e in report["history"]
    }
    delta = comparison(best["validation"], values[str(ref["selected_step"])])
    report["validation_comparisons"]["prior_ctc_selected"] = delta
    print(f"Selected CTC step {best['step']} vs {ref['attempt']} step {ref['selected_step']}"
          f" | fewer word errors {delta['word_errors_reduction']:+d}"
          f" | fewer character errors {delta['character_errors_reduction']:+d}", flush=True)
