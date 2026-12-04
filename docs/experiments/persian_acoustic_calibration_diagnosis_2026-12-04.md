# Persian acoustic calibration: metadata diagnosis

Source: `outputs/calibration-metadata-1796405020777240733/`, supplied by the user
after run `fa-acoustic-20261204T171732-b59eb1`. Local inspection was restricted
to JSON metadata and source code; no audio, model or experimental code ran.
There is no full hash-index/audio bundle here, so this is not an independent
verification of rendered waveform contents.

## Findings

The approximately 29% aggregate is not an established simulator ceiling. With
boost=100/beta=20, the two 60-second-target candidates realized 37.3751% and
21.4038% word-level timeline overlap. Their durations were 63.8535625 and
68.6346875 seconds. The duration-weighted aggregate is about 29.10%.

In the second candidate, one speaker supplies 49.00 word-seconds, the other
22.06. The fixed candidate's overlap cannot exceed 22.06 / 68.6346875 = 32.14%
even under perfect alignment of all of the shorter speaker's words. This is a
bound for that fixed candidate, not an upper bound for the corpus or FastMSS.
Measured word overlap is 21.4038%; utterance-extent overlap is 37.6052%.

The first candidate's extent overlap is 62.7278%, and word overlap 37.3751%.
In both cases original source views begin approximately 50ms before their first
aligned word and end 50ms after their last. Thus the leading/trailing trim is
present in the metadata; increasing boost alone does not resolve the remaining
imbalance. Internal nonword gaps reduce the word-level overlap relative to
extent overlap and must not be relabelled as simultaneous speech.

The two second-seed speakers have very different original turn lengths (one
source view is 8.64s). FastMSS's turn-level sampling can give roughly equal turn
counts while leaving markedly unequal speaker activity. This is a supported
contributor to the low outcome, not proof that all overlap variation is explained.

## Correction and evidence boundary

The reusable adapter adds optional greedy word-boundary source fragments with
a 1.5-second target and at most 50ms outer context. It preserves all source
words exactly once across the candidate pool, keeps their order/internal times,
does not cut single long words, and never rewrites original audio or alignments.
Text references now use the actual fragment, retaining parent source text/IDs
as provenance. Fragment and original-source usage are recorded separately.

Metadata-only grouping analysis on the supplied 32 clips predicts mean candidate
lengths of approximately 1.057s and 1.054s for the previously imbalanced speaker
pair (compared with 1.262s/1.056s for the other pair). These figures describe a
source-view plan; they are not generated-audio results or calibration success.
Segmentation changes turn lengths and sampling statistics and is not evidence
of natural conversation or useful Persian ASR.

The existing 12 profiles and 8-percentage-point acceptance tolerance remain
unchanged. No seeds are selected to discard the low-overlap result. All profiles
must be regenerated for the changed source views, with disjoint-seed validation
only after coverage passes. `inherit-prepared` copies verified acquisition and
alignment only, checking the unchanged preparation functions against the sealed
parent Git source. The short smoke, original SURT decode and review must rerun.
No old simulation/inference/calibration acceptance is transferred to new inputs.

Static syntax/JSON/notebook/Bash/diff inspection was performed. Regression tests
for segmentation and recovery guards were written, not run. Real Kaggle
segmentation, calibration coverage and validation remain pending.

## Pipeline interpretation

Cell 6 does decode the selected mixture. Text is in
`inference/meeting-0000.json`, at `branches[*].text`, alongside token IDs and
emission frames. Branch indices are not established persistent speaker IDs.
The original English tokenizer/checkpoint cannot establish Persian transcription
quality; no Persian adaptation or Persian WER computation is performed here.

The separate calibration cell creates bounded candidate mixtures and validates
measured overlap. Production then generates about one hour of mixtures at each
of 10/20/30/40% target overlap. `evaluate-full` runs the unchanged SURT decoder
and numerical diagnostics on each meeting; it stores text and statistics under
`full-inference/`. Four hours are aggregate mixture duration with repeated use
of the 110.28-second source pool, not four unique source hours or a single
continuous four-hour streaming-state test.
