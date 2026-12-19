# Research questions and evidence — Persian SURT 2.0

As of 2026-12-19, phase 1 is active. The questions concerning the full Persian
multi-talker system will be answered through phases 2–4.

| Research question | Evidence / measurement |
| --- | --- |
| Can the SURT Base-compatible recognizer adapt to Persian single-speaker speech? | The adapted RNN-T at epoch 8 B reached greedy WER 729/1,577 (46.23%) on the fixed CV27 validation sample. Independent dev review is pending. [Report](experiments/surt_cv27_rnnt_specaugment_2026-12-18.md) |
| How accurately does the full Persian SURT transcribe continuous overlapping speech? | Evaluate ORC-WER on protected multi-talker test data, with reference words and error counts. Full mixture training is planned. |
| How does recognition quality vary with the amount of overlap? | Report ORC-WER per measured overlap category, using fixed test references and normalization. |
| Can the adapted full Persian SURT emit streaming tokens before the audio ends and maintain bounded state? | Prior 1C-B technical evidence exists; check pre-EOF tokens, context-matched partition parity, reset, EOF/tail and memory on the final Persian checkpoint. |
| What computational performance and live latency does the adapted model achieve? | Measure compute RTF, live delivery latency, endpoint latency and resources under the documented hardware and streaming protocol. |
| How well does the model generalize to real held-out Persian overlapping speech? | Real-conversation data and independent evaluation required. |

See the [claims audit](final_claims_audit.md) and [roadmap](PERSIAN_SURT_ROADMAP_FA.md).
