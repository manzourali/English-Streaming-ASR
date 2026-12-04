# Persian acoustic Phase 1 — bounded smoke review

Reviewed 2026-12-04. Run: `fa-acoustic-20261204T145705-bb9000`.
Source: user-extracted private review bundle
`outputs/review-PRIVATE-1796398336187134982/`.

## Decision and scope

All five automatic gates report `passed`. The user confirmed listening to the
selected mixture and both references, a short audible overlap, and spot checks
of aligned word times at the beginning, middle and end of accepted clips.
The bounded acoustic compatibility smoke is accepted. The next operation is
overlap calibration, followed by four-hour generation only if calibration meets
the existing configured acceptance criteria. No adaptation/training is authorized
by this review. This does not accept the separate historical Persian gate 2.

## Observed evidence

- Acquisition: 32 clips / 5 speakers; stopped once enough eligible sources were
  available, before the transport cap.
- Alignment: all 32 clips accepted, none rejected; 110.28 seconds of unique
  decoded source audio; no header/decoded duration discrepancies in this run.
  Full-archive authenticity and historical source-integrity limitations remain.
- Selected meeting: `smoke/attempt-02/meeting.json`; first candidate had zero
  measured word overlap. Selected duration 23.222 seconds; aligned word overlap
  0.3138125 seconds, or 1.35136% of the mixture timeline. The nominal 20% label
  is not achieved or calibrated by this selected smoke.
- Original English SURT: two nonempty token branches, no reported numerical
  failures; both feature-mask branches active. Output text is English-like and
  does not establish Persian recognition or correct speaker attribution.
- Model state hash before and after is identical:
  `2456d414bf8db67c604c04339ad6f6150fd9cb3eb6e3313228167435be3bf739`.
  Report also verifies unchanged checkpoint/tokenizer assets.
- All 22 files present and referenced by the five-gate hash inventory matched.
  The other 145 referenced files are absent from this intentionally small
  bundle; their bytes were not independently reviewed here. The bundle is not
  a restart artifact. No local audio processing or model execution occurred.

Five-gates JSON SHA256:
`467429c44be85770766fe375073e30c73136f44848e3d7857177a8f9c8e4747b`.

## Production limits

The next Kaggle step records the user's approval against this exact run and
five-gate hash, then runs the existing bounded calibration. Failure to cover
10/20/30/40% word-level timeline overlap within the configured tolerance stops
before production; do not lower the criteria to bypass failure. Success allows
the existing balanced approximately four-hour generation and unchanged-SURT
evaluation. Four mixture hours repeat the current 110.28-second source pool;
they do not constitute four hours of independent source speech or a diverse
training corpus. New output must disclose repetition and realized overlap.

No four-hour output or calibration result has been observed at review time.
