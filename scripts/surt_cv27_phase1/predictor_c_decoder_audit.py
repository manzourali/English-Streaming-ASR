"""Compare two pinned Icefall decoders on the eight reviewed clips at C step 3000."""

import argparse
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch

from fit import FIT, Frontend, load_state, runtime
from phase_common import CFG, FA_PIN, ROOT, head, normalize_text, read, sha, verify, write, write_rows
from recognition import Recipe, import_file, persian_tokenizer, strict
from streaming_asr.metrics.asr import _edit_distance


CHECKPOINT = "PRIVATE-step-003000.pt"
CHECKPOINT_SHA = "b2055561aa2273f4e08d41d5507443ef4c68260c3dd6f0d1e1055e3bdf2e86f3"
TRAINING_RUNNER_SHA = "4c0000b945705abbf64be84e77f77c1c08657f58276ba7af51f572d54fd26063"
TRAINING_POLICY_SHA = "03736b6071c6a4d886704f53b7918685b8f9b2178f8ed07279cbf50f6d49d586"


def score(sp, reference, token_ids):
    hypothesis = normalize_text(sp.decode(token_ids))
    words = reference.split()
    hyp_words = hypothesis.split()
    chars = list("".join(words))
    hyp_chars = list("".join(hyp_words))
    return dict(exact_matches=int(reference == hypothesis), empty_texts=int(not hypothesis),
                emitted_tokens=len(token_ids), word_errors=_edit_distance(words, hyp_words),
                reference_words=len(words), character_errors=_edit_distance(chars, hyp_chars),
                reference_characters=len(chars)), hypothesis


@torch.inference_mode()
def decode(model, recipe, features, examples, sp):
    beam_search = sys.modules[recipe.greedy.__module__].modified_beam_search
    methods = ("greedy", "beam4")
    items, transcripts = [], []
    for number, row in examples.items():
        x = features[number].unsqueeze(0)
        encoded, lengths = model.encoder(x, torch.tensor([x.shape[1]], device=x.device))
        frames = lengths.item()
        if not 0 < frames <= encoded.shape[1]:
            raise ValueError(f"Invalid frame count for reviewed item {number}")
        encoded = encoded[:, :frames]
        if not encoded.isfinite().all().item():
            raise FloatingPointError(f"Nonfinite encoder output for reviewed item {number}")
        ids = (
            recipe.greedy(model, encoded, max_sym_per_frame=FIT["decode_max_symbols_per_frame"]),
            beam_search(model, encoded, lengths, beam=4)[0],
        )
        reference = row["text_normalized"]
        private = dict(item=int(number), reference=reference)
        item = dict(item=int(number), encoder_frames=frames)
        for key, tokens in zip(methods, ids, strict=True):
            item[key], hypothesis = score(sp, reference, tokens)
            private[key] = dict(hypothesis=hypothesis, token_ids=tokens)
        items.append(item)
        transcripts.append(private)
    totals = {key: {metric: sum(row[key][metric] for row in items) for metric in items[0][key]}
              for key in methods}
    for counts in totals.values():
        counts["wer"] = counts["word_errors"] / counts["reference_words"]
        counts["cer"] = counts["character_errors"] / counts["reference_characters"]
    return totals, items, transcripts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "receipt", "epoch-one", "icefall", "clips", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    report_path = args.parent / "predictor-c-resume.json"
    parent = read(report_path)
    identity = parent["identity"]
    evidence = parent["checkpoint"]
    if (parent.get("status") != "complete" or parent["steps"] != 3000 or parent["arm"] != "C"
            or identity["project_sha"] != head(ROOT) or identity["icefall_sha"] != CFG["icefall_revision"]
            or identity["tokenizer_sha256"] != FA_PIN["sha256"]
            or identity["runner_sha256"] != TRAINING_RUNNER_SHA
            or identity["policy_sha256"] != TRAINING_POLICY_SHA
            or evidence["file"] != CHECKPOINT or evidence["step"] != 3000
            or evidence["sha256"] != CHECKPOINT_SHA or not evidence["strict_model_reload"]):
        raise ValueError("Expected the complete, reviewed C continuation at step 3000")
    policy_path = verify(args.parent / "icefall_eight_clip_policy.json", TRAINING_POLICY_SHA)
    policy = read(policy_path)
    runner_source = verify(args.parent / "icefall_eight_clip.py", TRAINING_RUNNER_SHA)
    runner = import_file("cv27_c_step3000_training_source", runner_source)
    environment = runtime()
    sp, _ = persian_tokenizer()
    examples, frozen = runner.reviewed_records(
        SimpleNamespace(receipt=args.receipt, epoch_one=args.epoch_one, clips=args.clips), policy, sp)
    if frozen["manifests"]["train"] != identity["train_sha256"]:
        raise ValueError("Reviewed train manifest does not match the checkpoint")
    recipe = Recipe(args.icefall)
    state = load_state(verify(args.parent / CHECKPOINT, CHECKPOINT_SHA))
    if (state["step"] != 3000 or state["identity"]["arm"] != "C"
            or any(state["identity"][key] != value for key, value in identity.items())):
        raise ValueError("Saved model state does not match the reviewed training identity")
    model = recipe.single()
    strict(model, state["model"])
    del state
    for module in model.modules():
        if hasattr(module, "batch_count"):
            module.batch_count = 3000
    model.cuda().eval()
    features = runner.cache_features(Frontend(args.clips), examples)
    totals, items, transcripts = decode(model, recipe, features, examples, sp)
    write_rows(args.out / "PRIVATE-decoder-comparison.jsonl", transcripts)

    baseline = parent["history"][-1]
    comparable = tuple(key for key in totals["greedy"] if key not in {"wer", "cer"})
    matches = baseline["step"] == 3000 and all(totals["greedy"][key] == baseline[key] for key in comparable)
    rescued = [row["item"] for row in items if not row["greedy"]["exact_matches"] and row["beam4"]["exact_matches"]]
    regressed = [row["item"] for row in items if row["greedy"]["exact_matches"] and not row["beam4"]["exact_matches"]]
    output = args.out / "predictor-c-decoder-audit.json"
    write(output, dict(scope="cv27_c_step3000_reviewed_train_decoder_comparison", step=3000,
                       status="complete" if matches else "baseline_mismatch", reviewed_train_clips=len(items),
                       checkpoint_sha256=CHECKPOINT_SHA, parent_report_sha256=sha(report_path), identity=identity,
                       audit_sha256=sha(Path(__file__)), environment=environment, seed=CFG["seed"],
                       scorer=dict(normalization="Phase 1 Persian normalization",
                                   greedy_max_symbols_per_frame=FIT["decode_max_symbols_per_frame"],
                                   beam=dict(width=4, max_symbols_per_frame=1, length_normalized=True,
                                             temperature=1.0, blank_penalty=0.0, external_lm=False)),
                       matches_saved_greedy_baseline=matches, metrics=totals, items=items,
                       beam_rescued_items=rescued, beam_regressed_items=regressed,
                       optimizer_steps=0, elapsed_seconds=time.monotonic() - started))
    for method, counts in totals.items():
        print(f"{method} | exact {counts['exact_matches']}/{len(items)} | empty {counts['empty_texts']}/{len(items)}"
              f" | WER {counts['wer']:.2%} | CER {counts['cer']:.2%}", flush=True)
    print(f"Saved greedy baseline matches: {matches} | beam rescued: {len(rescued)}"
          f" | beam regressed: {len(regressed)}", flush=True)
    print(f"Share only the aggregate report: {output}", flush=True)
    if not matches:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
