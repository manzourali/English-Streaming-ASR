# Thesis mapping — Persian SURT 2.0

| Thesis section | Project component | Evidence status as of 2026-12-19 |
| --- | --- | --- |
| Problem definition | Continuous streaming Persian transcription with up to two simultaneous utterances | Research scope defined |
| Methodology | Adapt the original SURT 2.0 training pipeline from single-speaker Persian to full multi-talker SURT | Active [training phases](../phases.md) |
| Dataset and tokenizer | Common Voice 27.0 Persian, train-only 500-piece BPE and documented split policy | Corpus used for phase 1; BPE built; limitations noted in experiment reports |
| Recognition pretraining/adaptation | SURT Base-compatible encoder CTC adaptation, RNN-T-head transfer and joint fine-tuning | Training through epoch 8 reported; fresh-dev review prepared |
| Overlap dataset | Word-aligned FastMSS generation with measured overlap and source targets | Reusable implementation and 240-meeting acoustic experiment verified; training-scale mixtures planned |
| Full SURT adaptation | Transfer selected Persian recognizer, train with HEAT and auxiliary losses on Persian mixtures | Planned; export compatibility already reported |
| Experimental evaluation | WER/CER, ORC-WER, independent data and stateful streaming behavior | Single-speaker development results available; final multi-talker test and latency pending |
| Discussion and reproducibility | Checkpoint provenance, training recipes, data limitations, evidence and artifact policy | Recorded per experiment; final synthesis follows evaluation |

The [roadmap](PERSIAN_SURT_ROADMAP_FA.md) and [experiment reports](experiments/)
provide the corresponding methods and empirical evidence.
