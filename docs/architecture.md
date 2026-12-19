# Active architecture — Persian SURT 2.0

The sole ASR research model is SURT 2.0. Training and model execution use the
pinned Icefall recipe, with a released SURT Base checkpoint as initialization
and a fixed Persian BPE learned on Common Voice 27.0 train text.

## Model and training path

```text
Phase 1: clean Persian 16 kHz audio → 80-bin log-Mel → streaming Zipformer
         → stateless predictor + RNN-T joiner → Persian token sequence
                        ↓ transfer selected recognizer
Phase 3: Persian 16 kHz mixture → 80-bin log-Mel → DPRNN feature masks
         → shared streaming Zipformer → recipe's channel-tying layer
         → stateless predictor + RNN-T joiner → two Persian transcript streams
```

Phase 1 adapts a Base-compatible encoder through CTC before training the
RNN-T heads and then the joint recognizer. Phase 2 prepares Persian mixtures
from word-aligned, split-controlled source audio. Phase 3 integrates the
recognizer into the full SURT model and trains with HEAT reference assignment
and the recipe's RNN-T and auxiliary losses. Transcript streams can be reused
across speaker turns. See [training phases](../phases.md) and the
[CV27 runbook](KAGGLE_SURT_CV27_PHASE1_FA.md).

## Streaming

The prior 1C-B implementation provides bounded full-model state and
same-context partition parity evidence for its pinned checkpoint/protocol.
The fine-tuned Persian full model requires its own state and timing evaluation
under the [streaming contract](SURT_1CB_STATE_CONTRACT.md).
`SURT2StreamingASR`, `TorchSURTBackend` and the generic native-export path
remain integration utilities that require compatible trained modules.
`StreamingASRPipeline` forwards every chunk to SURT. VAD/OSD diagnostics are
outside the recognition path. WhisperRT and other ASR-model comparisons are
outside the research scope.

The [dependency map](phase_dependency_map.md) describes the active training
and evaluation sequence.
