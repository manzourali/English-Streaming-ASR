"""Continue the reviewed SURT-initialized CTC model from a complete pass boundary."""
import hashlib
from pathlib import Path
import shutil
import tarfile

from lhotse.utils import fix_random_seed

from phase_common import CFG, FA_PIN, ROOT, atomic, head, read, verify


REPORT = "ctc-continue.json"
PARENT = "ctc-control.json"


def restore_inputs(args, policy, environment):
    spec = read(args.continue_policy)
    verify(args.policy, spec["control_policy_sha256"])
    bundle = args.pilot / "PRIVATE-ctc-recovery.tar.gz" if args.pilot.is_dir() else args.pilot
    if not bundle.is_file():
        raise FileNotFoundError("Set CONTROL_INPUT to the original control.0fTova/PRIVATE-ctc-recovery.tar.gz")
    parent = args.out / "PRIVATE-parent"
    parent.mkdir()
    checkpoint = f"PRIVATE-ctc-{spec['start_step']:06}.pt"
    limits = {PARENT: 2**20, checkpoint: 512 * 2**20, "PRIVATE-train-subset.jsonl": 64 * 2**20,
              "freeze/validation.jsonl": 8 * 2**20, "freeze/frozen.json": 8 * 2**20}
    with tarfile.open(bundle, "r|gz") as archive:
        for member in archive:
            if member.name not in limits:
                continue
            if not member.isfile() or not 0 < member.size <= limits[member.name]:
                raise ValueError("Invalid member in CTC recovery")
            target = parent / member.name
            target.parent.mkdir(exist_ok=True, parents=True)
            with archive.extractfile(member) as stream:
                atomic(target, lambda out: shutil.copyfileobj(stream, out))
            del limits[member.name]
    if limits:
        raise ValueError(f"Missing required CTC recovery files: {sorted(limits)}")
    old = read(verify(parent / PARENT, spec["report_sha256"]))
    verify(parent / checkpoint, spec["checkpoint_sha256"])
    pins = old["identity"]
    last = old["history"][-1]
    if (old["attempt"] != spec["attempt"] or old["status"] != "complete"
            or old["policy"] != policy or pins["encoder_source"] != "audited_warm_start"
            or pins["project_sha"] != head(ROOT) or pins["icefall_sha"] != CFG["icefall_revision"]
            or pins["tokenizer_sha256"] != FA_PIN["sha256"] or pins["versions"] != environment["versions"]
            or pins["precision"] != environment["precision"] or old["test_scored"]
            or not last["checkpoint"]["strict_model_reload"] or last["checkpoint"]["sha256"] != spec["checkpoint_sha256"]
            or last["passes"] != spec["completed_passes"] or last["step"] != spec["start_step"]
            or old["selected_step"] != old["durable_step"] or old["selected_step"] != spec["start_step"]):
        raise ValueError("Expected the reviewed SURT-initialized CTC checkpoint and its original environment")
    return spec, parent, old


def verify_resume(report, model, optimizer, scheduler, measure, frontend, validation, sp, deadline, out):
    last = report["history"][-1]
    rates = [group["lr"] for group in optimizer.param_groups]
    if rates != [last["lr"]] or scheduler.get_lr() != rates:
        raise ValueError("Restored ScaledAdam and Eden learning rates do not match the saved pass")
    baseline = measure(model, frontend, validation, sp, deadline, out / "PRIVATE-restored-validation.jsonl")
    keys = ("utterances", "word_errors", "reference_words", "character_errors", "reference_characters",
            "empty_normalized_texts", "emitted_tokens", "distinct_normalized_outputs", "exact_matches")
    differences = [k for k in keys if last["validation"][k] != baseline[k]]
    proof = dict(step=last["step"], completed_passes=last["passes"], checkpoint_sha256=last["checkpoint"]["sha256"],
                 optimizer_entries=len(optimizer.state), eden_batch=scheduler.batch, eden_epoch=scheduler.epoch,
                 learning_rate=rates[0], mismatches=differences, validation=baseline)
    report["resume_evidence"] = proof
    if differences:
        raise ValueError(f"Restored validation differs before the first update: {differences}")
    print(f"Restored step {last['step']} | ScaledAdam + Eden | validation reproduced"
          f" | WER {baseline['wer']:.2%} | CER {baseline['cer']:.2%}", flush=True)


def schedule(sampler, policy, epoch, step):
    # The RNN-T pilot ended at pass 3. Plan the new pass independently of its training loop.
    sampler.set_epoch(epoch)
    fix_random_seed(policy["seed"] + epoch)
    digest = hashlib.sha256()
    for batch in sampler:
        digest.update((",".join(cut.id for cut in batch) + "\n").encode())
        step += 1
    return dict(step=step, batch_order_sha256=digest.hexdigest())
