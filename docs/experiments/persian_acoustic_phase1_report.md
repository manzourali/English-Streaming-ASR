# Persian acoustic Phase 1 — implementation and evidence status

Date: 2026-12-04. Scope: a separate acoustic feasibility experiment using the
unchanged English SURT 2.0 Base checkpoint/tokenizer. Existing accepted phases,
English evaluation behavior and historical reports are preserved.

## 1. Repository audit and change inventory

[Audit, inspected paths, source pins and initial plan](persian_acoustic_phase1_audit_2026-12-04.md).
The working tree was clean before implementation. No branches, commits, pushes,
dependency installation, local tests, audio processing or model loads were made.
Only small official upstream source files were fetched for compatibility review.

New files:

| File | Purpose |
| --- | --- |
| `src/streaming_asr/simulation/__init__.py` | Reusable package API |
| `src/streaming_asr/simulation/contracts.py` | Original-text mapping, strict word validation, interval union and overlap definitions |
| `src/streaming_asr/simulation/alignment.py` | Persian-only pinned CTC processor and Viterbi word extraction, no UNK/utterance fallback |
| `src/streaming_asr/simulation/fastmss.py` | Validated Lhotse sources, configurable N-speaker simulator adapter, references/provenance/audio validation |
| `configs/persian_acoustic/phase1.json` | Independent source, calibration, audio, disk and review limits |
| `configs/persian_acoustic/requirements-simulation.txt` | Overlay configuration dependency pins |
| `configs/persian_acoustic/requirements-native.txt` | Required native RIR dependency pin, even for dry FastMSS imports |
| `configs/persian_acoustic/requirements-alignment.txt` | Separate Persian processor dependency pins |
| `scripts/persian_acoustic/common.py` | Kaggle guard, immutable receipts, source/config seals, stage lock, budget |
| `scripts/persian_acoustic/acquisition.py` | Existing Probe/RangeReader/cache/metadata reuse, bounded 429 backoff, available-member selection |
| `scripts/persian_acoustic/prepare.py` | Bounded source decode, explicit resampling, alignment quarantine and source CutSet |
| `scripts/persian_acoustic/generate.py` | One smoke sample, reviewed calibration, balanced production and per-meeting resume |
| `scripts/persian_acoustic/diagnostics.py` | Existing English load/decode, read-only hooks, CTC/Joint separation, model/asset identity |
| `scripts/persian_acoustic/download_aligner.py` | Bounded integrity-checked public alignment model cache with existing reservation helper |
| `scripts/persian_acoustic/report.py` | Observed aggregate reports and small private review bundle |
| `scripts/persian_acoustic/run.py` | Explicit CLI stages, five-gate report, production approval enforcement |
| `scripts/persian_acoustic/env.sh` | Independent paths and accepted runtime linkage |
| `scripts/persian_acoustic/setup.sh` | Protected-stack audits, isolated FastMSS overlay and alignment environment |
| `tests/test_persian_acoustic.py` | Contract tests, written but not executed |
| `docs/KAGGLE_PERSIAN_ACOUSTIC_PHASE1_FA.md` | Exact-pushed-SHA Kaggle cells, secret bridge, review boundary and resume |
| `docs/experiments/persian_acoustic_phase1_audit_2026-12-04.md` | Audit and implementation plan |
| `docs/experiments/persian_acoustic_phase1_report.md` | This dedicated report |

Modified existing file: **README.md only**, appending integration documentation,
reuse example, evidence boundaries and the official academic citation. No shared
utility behavior, prior configuration, notebook phase or model script was edited.

## 2. Limited CV27 API acquisition

**Not executed / not passed in this session.** The local host is not Kaggle and
has no authorized Kaggle Secret runtime. Existing prior access evidence remains
historical; it is not counted as success for the new smoke.

Configured source: Common Voice Persian 27.0, release
`cv-corpus-27.0-2026-09-11`, dataset `cmu5xazgy00finq074vaqo1b3`, CC0-1.0.
The new stage uses `UserSecretsClient().get_secret('Persian_ASR_SURT')` through
the existing `MDC_API_KEY` child environment mechanism, then the existing `Probe`,
`clean_key`, identity check, signed URL and `RangeReader` implementation.
It preserves the old cumulative 256MiB reservation cap and cache ledger, with
new reservations limited to the remaining cumulative allowance. The initial
16MiB per-command cap was removed after the observed run reached it with complete
metadata but no usable audio pool. Existing charged traffic remains counted;
complete cached blocks are reused. Periodic cache-only metadata joins stop
acquisition early once 32 eligible clips from at least two speakers are available.
No complete archive download. This correction still needs a real Kaggle rerun.

All complete available cached members are joined to bounded complete train.tsv
before seeded speaker/clip selection. The smoke profile retains 8–32 clips,
at least two source speakers, positive votes and no down-votes. Local member
checksums validate transport/cache consistency, not authenticity or the
full-archive API checksum. Source diversity, durations and access success remain
unknown until acquisition/decoding reports exist.

Exact operational stop: if the sequential gzip prefix lacks enough complete
matching audio within these limits, stop rather than fetching the whole archive.
Restoring only selected MP3s without the original ledger/cache is insufficient
for this authenticated Range-cache acquisition route.

## 3. Persian forced alignment

**Not executed / not passed.** Implemented candidate: Persian-trained XLSR CTC at
`jonatasgrosman/wav2vec2-large-xlsr-53-persian`, revision
`234714078a1398a9db88194c5a40fefe6f376dc1`. The official model card explicitly
documents Persian training and 16kHz input. The original SURT tokenizer is never
used for Persian alignment targets.

Real CTC forced alignment must cover every target-character occurrence. Words
retain original transcript spans, normalized forms, posterior score and actual
frame-derived timestamps. ZWNJ joins within a word. Unsupported characters,
blank/UNK targets, failed alignment, low confidence, nonmonotonic or invalid times
are quarantined. Actual decoded duration is retained separately from MP3 header
duration. No fabricated or uniform timestamps are substituted.

The default score threshold is an uncalibrated automatic quality filter. Its
reliability on CV27 must be established through real sample inspection; it is
not a validated Persian alignment accuracy result. Successful-alignment count,
failure reasons, unique source duration and source speaker count are **unmeasured**.

## 4. Short two-speaker FastMSS sample

**Not executed / not passed.** The reusable adapter is implemented against
FastMSS `43cdb64fe9ffd2b1b844009ab8ad7eaf7cd1fd80`; its installed Python/YAML
files are compared to pinned Git bytes before the runtime audit passes.
The initial smoke is one approximately 20-second, two-speaker sample. No large
calibration collection or production begins before its SURT compatibility gate.

Outputs preserve mixture, per-speaker references/transcripts, word alignments,
activity, original clip references, speaker metadata, seed/config and Lhotse
CutSet. Float offsets are snapped to the actual sample placements used by
FastMSS. Mix and references share the accepted -23 LUFS scalar normalization.
Audio is mono 16kHz FLOAT WAV; source resampling is explicit and recorded.

Target overlap and realized overlap are separate. Main activity is the union
of forced-aligned word intervals per speaker, not the whole utterance envelope.
For two speakers, D2/T is timeline overlap; D2/A is overlap relative to all
speaker-seconds; 2D2/A measures the fraction of active speaker-seconds in overlap.
Utterance-envelope overlap is recorded separately. No overlap measurements exist
for this session.

## 5. Original SURT on that same sample

**Not executed / not passed.** The adapter calls the existing accepted English
`load()` and `decode()` functions without changes. This retains original source
audits, strict checkpoint load, English token identities, FP32/B=1, beam=4,
chunk=32/left-chunks=4 and KaldifeatFbank defaults. No training/loss call occurs.

Recorded on successful execution: original checkpoint/tokenizer hashes,
before/after full model-state digests, tensor shapes/distributions/zero and
NaN/Inf counts, encoder and mask time windows, per-branch mask means, auxiliary
CTC linear logits and CTC LogSoftmax outputs, posterior/blank/entropy statistics,
and transducer joiner logits from beam search. The ReLU masks are nonnegative
multipliers on acoustic features that feed the two transcription branches.
The simulator supplies the source-reference WAVs for each mixture.

Consecutive output-window statistics are available, but this path is the accepted
whole-file bounded-context decode. It does not establish a new incremental-state
streaming equivalence or live-latency result. All numerical statistics, model
runtime behavior and checkpoint immutability during execution are **unmeasured**
in this session. No Persian recognition capability is claimed.

## Production and final evaluation status

**Not started.** `five-gates.json` is created only after all five successful
receipts and all artifact hashes verify. Production/calibration additionally
require a user review receipt bound to that exact report hash; no such approval
has been obtained or generated. The user's requested approval boundary remains.

After approval, short calibration selects boost factors by measured overlap;
failure to cover any requested target within the configured tolerance stops
generation. Production assigns balanced seeded target levels, accumulating
about one hour of measured mixture duration per level, with the final complete
utterance retained. Repetition counts distinguish mixture hours from unique
source hours. Disk is estimated before generation and per meeting. Completed
meeting/inference receipts support resume; incomplete attempts stay intact.
Reports expose final target errors rather than calling nominal labels exact.

The small smoke pool is intentionally reusable for a technical acoustic test;
it must not be presented as a diverse four-hour unique-source training dataset.
Larger future pools use the same reusable module with separately configured
acquisition/quality limits. No train/validation/test splits are introduced.

## Validation actually performed

- Read-only repository and pinned upstream source inspection.
- Python files parsed with `ast.parse`; configuration parsed as JSON; no imports
  or experimental code executed by this inspection.
- Shell files and documented shell cells checked for Bash syntax.
- Git diff/whitespace and final file inventory inspected.

Unit tests were written, **not run**, under the standing project rule requiring
explicit test authorization and Kaggle execution. No GPU runtime is connected
here. No API dataset/audio request, forced alignment, FastMSS real sample, SURT
sample or four-hour dataset has been validated. These are exact remaining
acceptance blockers, not successful experiment results.

## Primary references and reuse

- [Official FastMSS and its academic citation](https://github.com/popcornell/FastMSS):
  Polok et al., *Mind the Gap: Impact of Synthetic Conversational Data on
  Multi-Talker ASR and Speaker Diarization*, Proc. Interspeech, 2026.
- [Official Persian XLSR model card](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-persian).
- [CV27 source](https://mozilladatacollective.com/datasets/cmu5xazgy00finq074vaqo1b3).
- README provides dependency boundaries, source manifest schema, overlap
  definitions, output structure and a reusable N-speaker adapter example.
- [Kaggle workflow](../KAGGLE_PERSIAN_ACOUSTIC_PHASE1_FA.md) supplies all execution
  cells, five-gate review, explicit approval schema and restart requirements.

## User-reported Kaggle progress and smoke correction — 2026-12-04

Run `fa-acoustic-20261204T143852-d6ad45`: the user supplied acquisition log
lines ending in 32 eligible clips / 5 speakers, ready=True, and successful
completion of acquisition and alignment. These are user-reported observations;
the complete receipts and audio have not been independently reviewed here.

The subsequent FastMSS smoke command reached the measured-overlap gate and
failed with zero word-level overlap. No simulation gate or SURT compatibility
gate passed. The former single seeded 20-second draw was insufficient as a
reliable smoke-selection policy: a nominal target is not a measured guarantee.
The correction allows at most four 20-second candidates, seeds base+0 through
base+3 and alternating boosts 1.5/5.0, stopping at the first positive measured
word-level overlap. Every candidate and its outcome remain available. This
selected compatibility sample is biased and does not calibrate a 20% target.
All-zero outcomes still fail. Inference and the private review bundle consume
the selected receipt path; four-hour production remains approval-gated.

Recovery requires a new run at the newly pushed commit; old markers, source
files and shared caches remain intact. Acquisition reuses the bounded cache;
alignment runs again for the new immutable run. The correction has received
static syntax/diff inspection only. Regression tests were written, not run;
real FastMSS/Kaggle verification remains pending.

## Calibration failure and source-view correction — 2026-12-04

The user supplied successful five-gate evidence and approved four-hour generation
for run `fa-acoustic-20261204T145705-bb9000`; see the dedicated
[smoke review](persian_acoustic_phase1_review_2026-12-04.md). Production did not
start: the initial calibration means for boosts 0.15/0.5/1.5/5.0 were
0%/0%/0.85%/0.68% word-level timeline overlap. No requested level was covered.
That failure is preserved and is not converted into an accepted result.

The selected smoke's receipt exposes 24.5624% utterance-extent overlap but only
1.35136% word overlap. Leading/trailing context absorbs much of the nominal
overlap. Static inspection of the exact pinned FastMSS simulator (SHA256 matches
the configured `9601d8e3...2c7ff`) and `hmm_turn_taking.py` confirms that boost
rescales transition probabilities; `beta_ir` and `beta_bc` separately control
sampled overlap depth. Increasing boost alone is not a percentage controller.

The reusable adapter now optionally creates sample-aligned Lhotse source views
from first to last aligned word plus 50ms padding, preserving all words,
internal pauses, original waveforms and original alignments. View offsets are
recorded alongside meeting placements. Smoke, calibration and production use
the same configured source views. The default adapter API without this option
continues to expose the full source recording.

Nine explicit boost/depth profiles, each at two shared seeds, are calibrated at
the 60-second production length. Ratios are duration weighted. If calibration
covers every level, four additional target-specific meetings with disjoint seeds
validate the selected settings. Both coverage and validation must meet the
unchanged 8 percentage-point tolerance. Production uses the complete selected
profile, then fails its own gate if final measured target errors exceed tolerance.
The notebook separates calibration from production to expose this decision.

These are code corrections, not observed successful calibration. Regression
tests for source-view rebasing and independent calibration validation were
written but not run. Only static Python/JSON/notebook/Bash syntax and diff
inspection were performed locally. The changed implementation/configuration
requires a fresh exact-commit run; existing downloads and model caches remain,
and the old failed run/approval retain their original meaning. Do not copy the
old approval into a different run. Four-hour data has not been generated here.

## Second calibration report and bounded extension — 2026-12-04

The user reported run `fa-acoustic-20261204T161903-f621b3` calibration means:
1.52%, 3.19%, 9.89%, 17.73%, 15.59%, 16.22%, 26.56%, 27.18%, 29.36%.
Targets 10/20/30% have nearby calibration candidates, but 40% is 10.64 percentage
points from the best observed value, outside the unchanged 8-point tolerance.
Coverage therefore failed before independent validation; production did not
start. These observations do not establish an achievable upper bound or a
monotonic relationship between boost and word overlap.

Three profiles are appended: boost=100/beta=4, boost=100/beta=20, and a
transition prior containing only overlap transitions with beta=100. No source
view, adapter, seed, duration, target or acceptance threshold is changed. These
extreme settings probe feasibility and are not evidence of natural conversation
statistics. Their real output and validation remain unobserved.

New `inherit-calibration` recovery supports only this append-only change in a
fresh initialized run. It checks the parent's approved five-gate inventory,
original config content against its pinned Git blob and sealed implementation
hash, unchanged prerequisite implementation/configuration, each calibration
candidate's profile/seed and sealed files. Prerequisite artifacts and old
calibration candidates are copied with checksums and explicit parent provenance;
audit reruns under the new commit. Old percentages are recomputed from receipts.
The parent's paths/files must remain available, as retained manifests reference
its original sources. No prior approval is silently transferred to a different
five-gate hash. The current-run approval cell remains an explicit user action.

Only six new calibration candidates are needed when inheriting nine profiles;
four disjoint-seed validation candidates run only if target coverage passes.
If the extended grid still fails, stop and inspect the preserved report rather
than relabelling low overlap or relaxing tolerance. Recovery guards and reuse
regression tests were written, not run; static source/notebook/Bash/JSON and
whitespace inspection passed. Kaggle verification remains required.

## Metadata diagnosis of the second failure

The user's metadata bundle `calibration-metadata-1796405020777240733` reveals
37.38% and 21.40% in individual strong-profile candidates, rather than a universal
29% ceiling. Unequal turn durations produce strongly unequal speaker activity
in the second candidate. See the [detailed diagnosis and pipeline interpretation](persian_acoustic_calibration_diagnosis_2026-12-04.md).
The subsequent correction adds word-boundary source fragments and prepared-only
inheritance. Original source waveforms, word alignment, acceptance tolerance,
seeds, 12 profiles and SURT assets remain unchanged. Smoke, inference and all
calibration profiles must be regenerated for the changed simulation inputs;
acquisition/alignment can be inherited after their preparation functions and
artifact seals verify. This correction has static inspection only, not a
successful Kaggle calibration result.

## Successful calibration, then production peak overflow

The user reported run `fa-acoustic-20261204T174956-722294` completing calibration
and disjoint-seed validation. Production then completed 42 meetings and failed
on `meeting-0042` with the generic `Silent or clipped output` gate. The supplied
Kaggle read-only audio summary measured raw mixture peak 0.569885254 and raw
speaker peaks 0.388916016 / 0.320098877, all finite and below full scale.
The target-normalized FLOAT `input.wav` peak was 1.034026027, with one sample
at absolute amplitude >=1 and no nonfinite values. This supports loudness-gain
overflow, not a silent source or demonstrated irreversible raw PCM clipping.

The adapter now checks target-gain peaks for mix and both references before
writing final files, attenuating all three equally only on overflow. The largest
overflowing stream is brought to 0.99; valid old gains are unchanged. Raw PCM
saturation and silence still fail. The loudness target remains -23 LUFS, but
attenuated cases explicitly record the lower estimate and shared gain reduction
in `normalization.json` and the meeting receipt. For the reported mixture,
attenuation would be about 0.38dB if no reference imposes a stricter limit.
This estimate is not a new experimental result.

`inherit-production` permits only this audio overflow-policy config change,
checks unchanged preparation helpers and simulator scheduling AST against the
sealed parent Git source, verifies the successful calibration and every complete
meeting's seed/profile/plan and hashes, and copies completed meetings unchanged
into a new exact-commit run. New audit/review/approval bind the child hash.
The failed attempt stays in the parent. A new deterministic attempt resumes at
index 42; neither acquisition/alignment nor the accepted calibration/old decode
needs to repeat. Source paths in inherited receipts can still reference the
preserved parent. User-facing instructions are in the updated Kaggle notebook.

Gain-policy and production-prefix integrity regression tests were written, not
run. Only static syntax/source/config/notebook/Bash/diff inspection was performed.
Successful execution of this recovery, final four-hour generation and full
inference are still pending Kaggle evidence.

## Final Kaggle evidence reviewed — 2026-12-04

The subsequent completed run `fa-acoustic-20261204T182016-9ef778` produced
240 meetings / 14402.3319375 seconds. Measured overlap levels were 11.6749%,
21.9459%, 28.4310% and 39.6490%, all within tolerance. The ordered full-inference
list covers exactly the same 240 meetings, with zero reported numerical failures
and identical model-state hashes before/after. The supplied JUnit XML records
30 passed, zero failed/errors/skipped. All 59 locked implementation files match
local source; 29 distinct present stage-referenced artifacts match their hashes.
The bounded engineering objective is successful. This establishes simulation
and numerical inference on mixtures generated from 110.28 seconds of unique
source speech. Persian transcript quality and stateful streaming each require
their own evaluation protocol.
See the [final review, integrity limits and conclusions](persian_acoustic_phase1_final_review_2026-12-04.md).
Earlier pending/failed entries above remain the chronological implementation
record and are superseded for final observed status by this review.

## Notebook 17 smoke follow-up — 2026-12-07

Notebook 17 passed on the same Phase 1 smoke WAV. One forward pass through
the English SURT Base produced the same 91 and 29 token IDs and emission
frames as the Phase 1 baseline. The notebook used the Persian BPE from
`assets/lang_bpe_500_fa` to render those IDs as a second text output.
The CTC summaries matched exactly. The joiner mean differed by about
`4.63e-7` after pooling the Phase 1 per-call statistics.
[Numeric comparison and audit evidence](persian_acoustic_phase1_final_review_2026-12-04.md#notebook-17-smoke-follow-up--2026-12-07).
