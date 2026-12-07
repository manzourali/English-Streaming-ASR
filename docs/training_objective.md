# Phase 8 — Training objective and target representation

## Input

The input is the existing Phase 3 mono synthetic mixture at its recorded sample rate (normally 16 kHz). The training pipeline does not create a duplicate audio corpus; it references the existing mixture path in a model-specific JSONL manifest.

## Target

The legacy manifest for two source clips uses the following onset-order format:

```text
heat_two_channel_transcripts
channel 0: transcript of the source with earlier start time
channel 1: transcript of the other source
```

The current Icefall SURT recipe assigns reference utterances in start-time order
to the first available branch under HEAT. A branch becomes available when its
previous utterance ends. The same speaker can occupy different branches on
different turns, including in a two-speaker meeting. Use the pinned recipe's
per-utterance assignment and tokenization for multi-turn training.
[SURT 2.0 paper](https://arxiv.org/html/2306.10559)

## Loss

The selected SURT 2.0 recipe—not this project—must compute the exact transducer/HEAT loss and any documented mask-estimation or encoder-CTC auxiliary losses. The project refuses to substitute a generic cross-entropy loss because that would not train the selected architecture correctly.

## Output and evaluation mapping

The model produces two transcript streams with reusable branch indices. The
legacy two-source evaluator uses permutation-invariant WER with empty-channel
padding. The current SURT protocol uses utterance-level ORC-WER for multi-turn
transcription. The model's mask estimator operates on acoustic features to
support recognition. The implementation stores the provenance needed to
rebuild a target example:

- mixture/sample ID, path, sample rate, duration, and split;
- source/speaker IDs, source transcripts, source timing, overlap interval/ratio;
- source-order channel targets and target format;
- mixing seed, regime, relative gain, and overlap duration.

## Conditions

`base` creates no training batch. `clean` selects zero-overlap examples, `overlap` selects positive-overlap examples, and `mixed` retains both. These are intentionally small first conditions; test manifests are loaded only for leakage protection and are not passed to the training backend.
