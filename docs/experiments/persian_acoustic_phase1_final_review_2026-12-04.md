# Persian acoustic Phase 1 — final evidence review

Reviewed: 2026-12-04. Run: `fa-acoustic-20261204T182016-9ef778`.
Run commit: `b3c2e79086a0f121e2f6d7e6396d846670179a2b`.
Evidence supplied by the user:
`outputs/review-PRIVATE-1796411122430871291/`, plus
`contract-tests-20261204T190519-20166.xml` placed in that directory.

## Finding

The bounded engineering objective succeeded: real Persian word-aligned sources
were used to generate approximately four hours of two-speaker mixtures at four
controlled measured word-overlap levels, and every produced meeting passed the
original unchanged English SURT acoustic/numerical evaluation pipeline. The
reusable simulator adapter, segmentation, common-gain safety and recovery paths
have real Kaggle evidence and passing contract-test results.

This establishes data-generation and model-input feasibility. It does not
establish Persian recognition quality, waveform separation quality, persistent
speaker identities, natural-conversation quality, independent four-hour source
diversity or continuous four-hour stateful streaming. No training was performed.
The separate historical Persian gate 2 is not accepted or closed by this review.

## Generated data

| Target word overlap | Observed overlap | Mixtures | Mixture seconds | Absolute error, percentage points |
| --- | --- | --- | --- | --- |
| 10% | 11.6749% | 60 | 3600.0880000 | 1.6749 |
| 20% | 21.9459% | 60 | 3600.9035000 | 1.9459 |
| 30% | 28.4310% | 60 | 3601.0638750 | 1.5690 |
| 40% | 39.6490% | 60 | 3600.2765625 | 0.3510 |

Total: **240 meetings, 14402.3319375 seconds**, approximately 4h 00m 02.33s.
All target errors are below the configured 8-percentage-point tolerance; the
largest observed aggregate error is 1.9459 percentage points. The per-group
durations, counts and ratios were independently recomputed from the supplied
production meeting summaries and match the stored aggregate.

Source pool: 32 accepted clips / 5 speakers, 110.28 seconds of unique decoded
speech recordings, no rejected alignment clips, 100% automatic target word
coverage and no >20ms header/decoded discrepancies in this run. Production used
18,204 source-fragment placements across the 32 parent clips. This is extensive
reuse, not four unique source hours, independent train/test data or validation
of training-scale diversity. Word-boundary turns target 1.5 seconds and alter
conversation statistics; internal word times/pauses and original files remain.

The reported independent calibration validation overlaps were 11.9290%,
24.1316%, 26.8944%, 42.6295% for the four targets. Successful production therefore
follows both selection and disjoint-seed validation, not relabelling a nominal
overlap factor as a measured result.

## SURT evaluation

- The ordered production meeting list and full-inference meeting list match
  exactly: 240 unique meetings each, with no omission or duplication in summaries.
- `full-inference/report.json` and the completed receipt report zero numerical
  failures, evaluation/inference mode, unchanged original English assets, and
  successful CTC/Joint diagnostics. The inspected evaluator requires two branch
  structures and nondegenerate encoder/mask activity before passing each meeting.
  The small bundle excludes per-meeting full-inference diagnostics, so branch
  text quality/nonempty-branch rates were not independently reviewed here.
- Model state SHA256 is identical before and after:
  `2456d414bf8db67c604c04339ad6f6150fd9cb3eb6e3313228167435be3bf739`.
- Original checkpoint SHA256:
  `919bb9454526fb9ad963eb5a4168940a43c3b8331017a1c9ade477197c7072d4`.
- Reported evaluation-loop elapsed time is 1010.081 seconds (16m 50s), RTF
  0.07013 relative to generated mixture duration. This includes the instrumented
  evaluation loop and excludes model setup/loading and data generation. It is
  not live latency, a paper benchmark or a training-cost estimate.

The English checkpoint/tokenizer was not adapted; Persian WER, loss-based
adaptation and language competence were not established. Feature masks are not
waveform estimates, and no SI-SDR separation claim follows from these results.

## Recovery, tests and integrity

The successful run explicitly inherited 42 complete meetings and successful
calibration from `fa-acoustic-20261204T174956-722294`, then completed the remaining
production and full inference. Parent runs/failures were preserved. The peak
overflow correction attenuates mix and both references with one scalar only
when needed; it does not change timestamps or overlap. Loudness below the -23
LUFS target is disclosed in affected meeting normalization receipts. Those
individual production normalization receipts are outside this review subset,
so their aggregate count and loudness distribution were not audited here.

The supplied JUnit XML records **30 tests, 0 failures, 0 errors, 0 skipped** in
2.086 seconds. It contains the gain, segmentation, overlap, alignment-contract,
approval, integrity and recovery tests. Tests ran on the user's Kaggle runtime;
no local test/model/audio execution was performed for this review.

All **59** entries in the run's implementation lock match current local source
bytes, including the test file. Across current completed-stage and five-gate
inventories, **29 distinct present files** matched with no mismatches or conflicting
hashes; 2967 distinct referenced files were outside this small bundle. Most full audio, per-meeting diagnostics and original
source artifacts are intentionally absent from the small review bundle, so
their full inventories cannot be independently rehashed locally. The XML was
supplied separately and is not claimed to be covered by the original run seals.
Old ZIP index files included in this extracted bundle refer to earlier archives;
their archive bytes were not supplied and their SHA256 values are not proof of
the current extraction's integrity.

Reviewed file SHA256 fingerprints:

| File | SHA256 |
| --- | --- |
| `production/report.json` | `e4a429070976f2e85b49f2fbdc43eda04c82da01378e55d958a3a04c6f40126a` |
| `full-inference/report.json` | `b2a8fbd5f37b1ca4763fa797eba68d386466e7cf459296bb9195e1ba50ef11e9` |
| `calibration/report.json` | `687b8b193f3ac9df7f4e0d61df154f502cca58976714428b7a2c15abbef56552` |
| supplied JUnit XML | `6fda9651df834db3da6ada5f1c50804dcc89c296d3a0e3a66224c43ec59a1615` |

## Durable outcome and next boundary

The phase produced a reusable word-aligned Persian mixture generator and a
working exact-checkpoint evaluation path. More boost alone did not solve
word-level overlap; source context, comparable turn lengths and measured
calibration were necessary. Target loudness alone did not guarantee safe peaks;
joint peak-aware gain and preserved reference relationships were necessary.

No additional production or model rerun is needed to establish this bounded
technical outcome. Before treating the four-hour corpus as a qualitatively
reviewed dataset, spot-listen to final examples at each level, including the
recovered peak-overflow example, if not already done. This bundle is not a
restart backup: full WAV/manifest trees, source dependencies and canonical parent
paths remain necessary. Future adaptation planning needs substantially more
unique speaker/source coverage, independent splits and explicit Persian text
metrics. It must be authorized separately rather than inferred from this phase.
