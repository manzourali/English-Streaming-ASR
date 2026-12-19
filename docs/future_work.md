# Remaining research work — Persian SURT 2.0

As of 2026-12-19:

1. Review the epoch 8 weights on fresh CV27 development speakers using Notebook 32 and select the subsequent single-speaker training/checkpoint plan from those results.
2. Prepare word-aligned Persian overlap mixtures with documented source splits, actual overlap, source diversity and recipe-required training targets.
3. Transfer the selected Persian recognizer into full SURT and fine-tune the two-branch model on Persian mixtures using the native Icefall recipe. Retain the selected checkpoint and resumable training state.
4. Evaluate independent Persian multi-talker ORC-WER, single-speaker WER/CER, overlap conditions and incremental streaming behavior. Measure RTF, live delivery and endpoint latency under the recorded configuration.
5. Assemble reproducible model/config references, training and evaluation results, and limitations for the thesis.

The [active phases](../phases.md) and [detailed roadmap](PERSIAN_SURT_ROADMAP_FA.md)
contain the project sequence and evidence links.
