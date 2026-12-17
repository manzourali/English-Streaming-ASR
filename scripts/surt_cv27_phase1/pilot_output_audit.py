"""Compare output diversity on seen and held-out Persian speech with the same pilot weight."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import shutil
import tarfile
import time

import torch

from corpus import DATASET, extract
from fit import FIT, Frontend, load_frozen, load_state, runtime
from phase_common import CFG, FA_PIN, ROOT, atomic, head, normalize_text, read, rows, sha, verify, write
from recognition import Recipe, persian_tokenizer, strict
from streaming_asr.metrics.asr import _edit_distance


CHECKPOINT = "PRIVATE-step-004412.pt"
CHECKPOINT_SHA256 = "77dae81ae89eac0fc467e2c4ad2dd72ec4c696cdf4237318a4b928d95bed9ce3"
REPORT = "predictor-c-pilot.json"
TRAIN_MANIFEST = "PRIVATE-train-subset.jsonl"


def extract_inputs(path, destination):
    destination.mkdir()
    members = (REPORT, CHECKPOINT, TRAIN_MANIFEST, "freeze/frozen.json", "freeze/validation.jsonl")
    with tarfile.open(path, "r:gz") as archive:
        for name in members:
            member = archive.getmember(name)
            if not member.isfile():
                raise ValueError(f"Expected a regular recovery file: {name}")
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as stream:
                atomic(target, lambda out: shutil.copyfileobj(stream, out))
    return destination


def audit_clip_root(clips, archive, out, records):
    names = {row["source_id"] for row in records}
    if any(Path(name).name != name or not name.endswith(".mp3") for name in names):
        raise ValueError("Invalid CV27 path in audit manifests")
    missing = {name for name in names if not (clips / name).is_file()}
    if not missing:
        return clips, 0
    if archive is None or not archive.is_file():
        raise FileNotFoundError(f"{len(missing)} audit clips are missing. Mount the CV27 archive or the saved clip cache.")
    recovered = out / "PRIVATE-clips"
    print(f"Restoring {len(missing)} audit clips from the mounted CV27 archive", flush=True)
    verify(archive, DATASET["archive_sha256"])
    found = extract(archive, missing, recovered, time.monotonic() + CFG["data"]["preparation_seconds"])
    if found != missing:
        raise ValueError("The pinned CV27 archive is missing requested audit clips")
    for name in names - missing:
        (recovered / name).symlink_to((clips / name).resolve())
    return recovered, len(found)


@torch.inference_mode()
def decode(model, recipe, frontend, split, sp):
    totals = Counter(dict(exact_matches=0, empty_token_sequences=0, empty_normalized_texts=0,
                          emitted_tokens=0, word_errors=0, reference_words=0, character_errors=0,
                          reference_characters=0, sos_eos_id_emissions=0))
    lengths, reference_lengths, one_piece_ids, hypotheses = Counter(), Counter(), Counter(), Counter()
    for row in split:
        x, lens = frontend.batch([row])
        encoded, output_lengths = model.encoder(x, lens)
        frames = output_lengths.item()
        if not 0 < frames <= encoded.shape[1] or not encoded[:, :frames].isfinite().all().item():
            raise FloatingPointError("Invalid encoder output in pilot audit")
        ids = recipe.greedy(model, encoded[:, :frames], max_sym_per_frame=FIT["decode_max_symbols_per_frame"])
        ref = row["text_normalized"]
        hyp = normalize_text(sp.decode(ids))
        ref_words, hyp_words = ref.split(), hyp.split()
        ref_chars, hyp_chars = list("".join(ref_words)), list("".join(hyp_words))
        totals.update(exact_matches=int(ref == hyp), empty_token_sequences=int(not ids),
                      empty_normalized_texts=int(not hyp), emitted_tokens=len(ids),
                      word_errors=_edit_distance(ref_words, hyp_words), reference_words=len(ref_words),
                      character_errors=_edit_distance(ref_chars, hyp_chars), reference_characters=len(ref_chars),
                      sos_eos_id_emissions=ids.count(1))
        lengths[len(ids)] += 1
        reference_lengths[len(row["labels"])] += 1
        hypotheses[hyp] += 1
        if len(ids) == 1:
            one_piece_ids[ids[0]] += 1
    modal_id, modal_count = one_piece_ids.most_common(1)[0] if one_piece_ids else (None, 0)
    tied = bool(modal_count and list(one_piece_ids.values()).count(modal_count) > 1)
    result = dict(**totals, utterances=len(split), wer=totals["word_errors"] / totals["reference_words"],
                  cer=totals["character_errors"] / totals["reference_characters"],
                  emitted_length_histogram=dict(sorted(lengths.items())),
                  reference_bpe_length_histogram=dict(sorted(reference_lengths.items())),
                  distinct_single_piece_ids=len(one_piece_ids), most_common_single_piece_count=modal_count,
                  single_piece_mode_tied=tied, distinct_normalized_outputs=len(hypotheses),
                  most_common_normalized_output_count=hypotheses.most_common(1)[0][1])
    return result, None if tied else modal_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "frozen", "icefall", "clips", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    archive_path = args.pilot / "PRIVATE-recovery.tar.gz" if args.pilot.is_dir() else args.pilot
    has_direct_inputs = (args.pilot / CHECKPOINT).is_file() and (
        (args.pilot / "freeze" / "frozen.json").is_file() or (args.frozen / "frozen.json").is_file())
    extracted = not has_direct_inputs
    parent = extract_inputs(archive_path, args.out / "PRIVATE-inputs") if extracted else args.pilot
    frozen = parent / "freeze" if (parent / "freeze" / "frozen.json").is_file() else args.frozen
    parent_report_path = parent / REPORT
    report = read(parent_report_path)
    identity = report["identity"]
    baseline = report["history"][-1]
    if (report["status"] != "complete" or report["optimizer_steps"] != 4412 or baseline["step"] != 4412
            or baseline["checkpoint"]["file"] != CHECKPOINT or baseline["checkpoint"]["sha256"] != CHECKPOINT_SHA256
            or not baseline["checkpoint"]["strict_model_reload"] or identity["project_sha"] != head(ROOT)
            or identity["icefall_sha"] != CFG["icefall_revision"] or identity["tokenizer_sha256"] != FA_PIN["sha256"]):
        raise ValueError("Expected the pinned, complete lower-LR pilot checkpoint at step 4412")
    verify(frozen / "frozen.json", identity["frozen_sha256"])
    verify(frozen / "validation.jsonl", identity["validation_sha256"])
    validation = load_frozen(frozen, "validation")
    train = rows(verify(parent / TRAIN_MANIFEST, identity["train_subset_sha256"]))
    if (len(train) != 4000 or len(validation) != 256
            or any(row["split"] != "train" for row in train)
            or any(row["split"] != "validation" for row in validation)):
        raise ValueError("The audit requires the original training subset and fixed validation set")
    seen = sorted(train, key=lambda row: (
        hashlib.sha256(f'{CFG["seed"]}:pilot-output-audit:{row["source_id"]}'.encode()).digest(), row["source_id"]))[:128]
    seen_set_sha256 = hashlib.sha256("\n".join(row["source_id"] for row in seen).encode()).hexdigest()

    environment = runtime()
    recipe = Recipe(args.icefall)
    sp, _ = persian_tokenizer()
    clips, restored = audit_clip_root(args.clips, args.archive, args.out, validation + seen)
    frontend = Frontend(clips)
    state = load_state(verify(parent / CHECKPOINT, CHECKPOINT_SHA256), identity)
    if state["step"] != 4412 or state["validation"] != baseline["validation"]:
        raise ValueError("Checkpoint does not match the recorded evaluation")
    model = recipe.single()
    strict(model, state["model"])
    del state
    for module in model.modules():
        if hasattr(module, "batch_count"):
            module.batch_count = 4412
    model.cuda().eval()

    heldout, validation_mode = decode(model, recipe, frontend, validation, sp)
    saved = baseline["validation"]
    keys = ("utterances", "word_errors", "reference_words", "character_errors", "reference_characters",
            "empty_token_sequences", "empty_normalized_texts", "emitted_tokens", "sos_eos_id_emissions")
    matches = all(heldout[key] == saved[key] for key in keys)
    trained, train_mode = decode(model, recipe, frontend, seen, sp)
    path = args.out / "predictor-c-pilot-output-audit.json"
    write(path, dict(scope="cv27_pilot_seen_vs_held_out_output_audit", step=4412,
                     status="complete" if matches else "baseline_mismatch", optimizer_steps=0,
                     identity=identity, environment=environment, audit_source_sha256=sha(Path(__file__)),
                     checkpoint_sha256=CHECKPOINT_SHA256, parent_report_sha256=sha(parent_report_path),
                     training_sample_sha256=seen_set_sha256, matches_saved_validation_baseline=matches,
                     clips_restored_from_archive=restored,
                     same_modal_single_piece=train_mode == validation_mode
                     if train_mode is not None and validation_mode is not None else None,
                     metrics=dict(seen_train=trained, validation=heldout), elapsed_seconds=time.monotonic() - started))
    for name, result in (("train", trained), ("validation", heldout)):
        print(f"{name} | one piece {result['emitted_length_histogram'].get(1, 0)}/{result['utterances']}"
              f" | distinct one-piece IDs {result['distinct_single_piece_ids']}"
              f" | exact {result['exact_matches']} | WER {result['wer']:.2%} | CER {result['cer']:.2%}", flush=True)
    print(f"Share only the aggregate report: {path}", flush=True)
    if not matches:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
