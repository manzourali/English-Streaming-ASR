# Persian SentencePiece BPE for SURT

`bpe.model` and `tokens.txt` are machine-generated tokenizer artifacts from
notebook 16, build `cv27-20261205T195839-VzJpiL`. The 500-piece BPE was trained
on normalized sentences from the Persian `train.tsv` of Common Voice Scripted
Speech 27.0, release `cv-corpus-27.0-2026-09-11`.

The files contain the learned subword vocabulary, scores, and tokenizer
configuration. The source corpus and audio stay in private storage. The
expected SHA-256 values are pinned in
[`phase2.json`](../../configs/surt_tokenizer_swap/phase2.json).

[Common Voice dataset and terms](https://mozilladatacollective.com/datasets/cmu5xazgy00finq074vaqo1b3)
