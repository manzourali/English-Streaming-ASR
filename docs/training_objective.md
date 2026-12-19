# Training objective and target representation — Persian SURT 2.0

## Single-speaker Persian adaptation (phase 1)

Use clean CV27 Persian audio with normalized text encoded by the fixed Persian
500-piece BPE. The Base-compatible single-speaker recognizer is initialized
from the released English SURT Base. The observed recovery path first adapted
the encoder with CTC, then trained fresh RNN-T heads with the encoder frozen,
followed by joint adaptation using the pinned Icefall simple and pruned RNN-T
losses and the optimizer/scheduler configuration of each run.
See the [CV27 runbook](KAGGLE_SURT_CV27_PHASE1_FA.md) and
[transfer review](experiments/surt_cv27_rnnt_transfer_2026-12-18.md).

## Multi-talker Persian adaptation (phases 2–3)

The input is a mixture of word-aligned Persian source utterances with up to two
simultaneous speakers, with recipe-compatible mixture and source features.
Keep source IDs, split, transcript, start and end times, alignment, measured
overlap, relative gain, seed and provenance in the data manifests.

HEAT assigns reference utterances in start-time order to the first free branch.
A branch becomes available when its previous utterance ends. The same speaker
can occupy different branches on different turns. Use the pinned recipe's
per-utterance assignment and Persian tokenization.

For full SURT training, transfer the selected recognizer and initialize the
remaining mask, joint and encoder-CTC components using the audited target
checkpoint and recipe. Compute the native transducer, mask-estimation and
encoder-CTC losses with their exact configured schedules/weights. The simple
short-mixture manifest utilities are available for their own protocol; the
full training data path must produce the upstream-compatible source targets.

## Model selection and evaluation

Select checkpoints on validation/dev using the protocol for the corresponding
phase. Report WER/CER for single-speaker speech, ORC-WER for continuous
multi-talker transcription and PI-WER for the short two-source protocol.
Continuous output comprises two reusable transcript streams. Keep complete
resumable training state and the selected inference/transfer export.

[Training phases](../phases.md) · [SURT 2.0 paper](https://arxiv.org/abs/2306.10559) · [Pinned SURT recipe](https://github.com/k2-fsa/icefall/tree/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/egs/libricss/SURT)
