# Target system specification — Persian SURT 2.0

The target system performs continuous streaming Persian transcription with up
to two simultaneous utterances. As of 2026-12-19, single-speaker Persian
recognizer adaptation is in progress. Full Persian multi-talker fine-tuning
and final evaluation are the next research phases.

- Input: contiguous 16 kHz mono PCM.
- Features: recipe-compatible 80-bin log-Mel.
- Model: SURT 2.0 with DPRNN feature masks, shared streaming Zipformer,
  recipe-specific channel tying and stateless RNN-T.
- Vocabulary: the fixed 500-piece Persian BPE trained from Common Voice 27.0
  train text, with the exact special-token IDs from the tokenizer contract.
- Training: transfer the selected Persian single-speaker recognizer into full
  SURT and fine-tune on word-aligned Persian mixtures using HEAT and the
  pinned recipe's transducer and auxiliary losses.
- Output: two reusable Persian transcript streams.
- Evaluation: WER/CER for single-speaker recognition and ORC-WER for continuous
  multi-talker transcription, with corpus error/reference counts and documented
  overlap, split, normalization and decoding conditions.
- Streaming: pre-EOF tokens, context-matched packet parity, reset, EOF/tail,
  bounded state, compute RTF, live delivery and endpoint latency measured on
  the Persian full-model checkpoint.
- Research scope: SURT 2.0 only, with no WhisperRT or other ASR-model comparisons.
- Reproducibility: record source/model revisions, dataset hashes, tokenizer,
  features, configs, checkpoints, environment and experiment reports.

See the [training phases](../phases.md), [roadmap](PERSIAN_SURT_ROADMAP_FA.md),
[execution matrix](execution_matrix.md) and [state contract](SURT_1CB_STATE_CONTRACT.md).
