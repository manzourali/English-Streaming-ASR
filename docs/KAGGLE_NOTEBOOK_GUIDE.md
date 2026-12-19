# Kaggle notebook entry points

Follow the [active fine-tuning phases](../phases.md),
[CV27 runbook](KAGGLE_SURT_CV27_PHASE1_FA.md) and
[latest experiment reports](experiments/). Phase 1 single-speaker Persian
recognizer adaptation is in progress through epoch 8. Notebook 32 implements
the next fresh-dev review.

| Notebooks | Purpose |
| --- | --- |
| 11–14 | Earlier English data and native-export diagnostic scaffolds |
| 15 | Persian word-aligned acoustic mixture experiment with the English Base checkpoint |
| 16 | Standalone CV27 Persian BPE training with embedded tokenizer sources |
| 17 | Earlier tokenizer-swap diagnostic |
| 18, 20 | CV27 initial single-speaker adaptation and CTC recovery |
| 21 | Train RNN-T heads with the adapted encoder frozen |
| 22–28 | Joint recognizer training, epochs 1–7 |
| 29–30 | Paired checkpoint and decoding evaluation |
| 31 | Controlled epoch 8 SpecAugment experiment |
| [32](../notebooks/32_persian_surt_cv27_dev_review_kaggle.ipynb) | Evaluate four weights on fresh CV27 dev speakers |

Use the pins of the relevant experiment, preserve the prior run/cache and
restore the complete private checkpoint when continuing training.
See [environment compatibility](KAGGLE_ENVIRONMENT.md) and
[artifact retention](KAGGLE_SURT_ARTIFACTS_FA.md).
