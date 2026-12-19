# Reproducibility guide — Persian SURT 2.0

Use the runbook and pinned config for the specific experiment. The active
single-speaker pipeline is documented in
[CV27 Phase 1](KAGGLE_SURT_CV27_PHASE1_FA.md), with evidence in
[experiment reports](experiments/). Current evidence extends through the RNN-T
epoch 8 SpecAugment experiment. The full Persian multi-talker checkpoint and
its final test/streaming results are planned research outputs.

## To reproduce or resume an experiment

1. Use the full pushed project SHA, pinned Icefall SHA and environment declared by the experiment. Keep Kaggle's existing compatible environment and caches when possible.
2. Attach the authorized private official CV27 archive, frozen split/manifest receipts, tokenizer and exact parent checkpoint/recovery artifacts required by the chosen runbook.
3. Record commands, input hashes, seed, normalization, model arguments, optimizer/loss schedules, precision and hardware. Give each attempt its own directory and retain prior outputs.
4. For training continuation, restore complete model, optimizer, scheduler and RNG states as appropriate to the experiment and verify the applicable parent checkpoint and data hashes. Keep both the selected export and durable resume point.
5. Save small aggregate logs and reports with a hash index for review. Keep full audio, features, private transcripts and weights in the corresponding private recovery assets. Restore referenced canonical paths in fresh sessions.

The [artifact guide](KAGGLE_SURT_ARTIFACTS_FA.md) defines the review and recovery
bundles. Use [environment compatibility](KAGGLE_ENVIRONMENT.md) for the isolated
Icefall environment and [dependency freeze](dependency_freeze.md) for dependency
records. Local work is limited to editing/static inspection and small report
review. Execution, installation, download and model/audio work belong on
Kaggle; actual tests and experiments require user authorization.

## Final result reproduction

Preserve the selected Persian full-model checkpoint, recipe and source data
provenance, Persian BPE/normalization, protected test manifest, decoding and
streaming settings, private predictions, aggregate integer error/reference
counts and hardware/timing measurements. The final claims are based on the
corresponding executed protocols. See [training phases](../phases.md) and
[research claims](final_claims_audit.md).
