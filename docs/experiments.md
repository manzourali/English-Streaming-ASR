# Experiments — Persian SURT 2.0

The active experiments follow the [fine-tuning phases](../phases.md). Use the
specific experiment's pinned config, sources, revision, seed, data manifests,
checkpoint lineage, environment and output root. Preserve every attempt and
its full logs, and publish aggregate reports and hashes in `docs/experiments/`.

## Single-speaker recognizer (phase 1)

The [CV27 runbook](KAGGLE_SURT_CV27_PHASE1_FA.md) defines the sequence from CTC
encoder adaptation to RNN-T head transfer and joint training. Select weights
and decoding settings using validation/dev. Report corpus WER/CER with integer
counts, normalization, decoding method, sample and speaker counts. Monitor
train/validation trends and retain the parent, selected and latest resumable
checkpoints. Within-model controlled experiments such as the epoch-8
SpecAugment study use matched parent weights, sample order and training budget,
with paired uncertainty estimates. Notebook 32 implements the current
fresh-dev evaluation. [Latest report](experiments/surt_cv27_rnnt_specaugment_2026-12-18.md)

## Mixtures and full multi-talker training (phases 2–3)

Record the source split, source hours, clip/speaker counts, alignment, actual
mixture hours, overlap distributions, source reuse, generation seed and
augmentation configuration. The pinned FastMSS adapter and native Icefall SURT
training recipe provide the data/training path. Document the recognizer
transfer, initialized model components, HEAT/loss targets, hyperparameters,
training history and checkpoint recovery. Source or simulator diagnostics are
reported according to their experiment protocol.

## Final evaluation (phase 4)

Evaluate the selected full Persian SURT checkpoint on protected test data using
ORC-WER for continuous conversations, with overlap categories and complete
error/reference counts. Keep short-mixture PI-WER and single-speaker WER/CER
within their corresponding protocols. Use the same normalization and decoding
settings recorded for each evaluation. The streaming protocol checks pre-EOF
emissions, same-context chunk equivalence, reset, EOF/tail and bounded state.
Compute RTF, live delivery latency, endpoint latency and resource consumption
are reported separately; unmeasured values are `null`.

[Evidence and report retention](KAGGLE_SURT_ARTIFACTS_FA.md) · [State contract](SURT_1CB_STATE_CONTRACT.md)
