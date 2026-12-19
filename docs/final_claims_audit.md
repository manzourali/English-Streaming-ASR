# Research claims and validity — Persian SURT 2.0

Status as of 2026-12-19. Individual experiment reports define the scope of each
observed result.

| Claim | Current evidence |
| --- | --- |
| Official English SURT Base supports two-branch recognition in the bounded LibriCSS protocol | 28 successful decodes; ORC-WER 341/1,609 (21.19%) in the reviewed reference-segmented protocol. [Report](experiments/surt_libricss_eval_review_2026-12-03.md) |
| Persian single-speaker adaptation learns useful acoustic/text relationships | CTC and RNN-T training produced varied multi-token outputs and substantial validation WER reduction. Epoch 8 B reached 729/1,577 (46.23%) with greedy decoding on the fixed development sample. [Report](experiments/surt_cv27_rnnt_specaugment_2026-12-18.md) |
| SpecAugment improves generalization | Provisional evidence from one matched experiment on repeatedly used validation; fresh-dev review pending. [Report](experiments/surt_cv27_rnnt_specaugment_2026-12-18.md) |
| Persian word-aligned mixtures can be generated and consumed by the SURT recipe | 240-mixture acoustic/numerical experiment using the original English model, with source reuse documented. [Report](experiments/persian_acoustic_phase1_final_review_2026-12-04.md) |
| Fine-tuned Persian full SURT recognizes overlapping speakers | Planned phase 3–4, with final held-out ORC-WER pending |
| Persian full-model streaming quality and live system latency | Prior 1C-B bounded-state technical evidence; adapted-checkpoint measurements pending |
| Generalization to real Persian conversations | Requires independent real overlap data and evaluation |

## Threats to validity

- Repeated validation use and the limited population of train/development speakers can affect checkpoint selection and apparent generalization.
- Cross-release speaker identity continuity, completeness of exposure history, reencoded/trimmed duplicates and MP3 integrity need consideration when interpreting independent data claims.
- Simulated meetings and source reuse affect acoustic diversity and comparability with natural conversations.
- HEAT branches are reusable across turns. ORC-WER on them evaluates transcription.
- Computational RTF and live delivery/endpoint latency describe different measurements.

## Responsible reporting

Relate claims to the data, normalization, decoder, metric, revision and measured
protocol. Follow the [active phases](../phases.md) for the final empirical
results. The research output is continuous text transcription with up to two
simultaneous Persian utterances.
