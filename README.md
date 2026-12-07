# Persian Streaming ASR with Overlapped Speech — SURT 2.0

The research goal is to adapt SURT 2.0 for continuous Persian transcription with
up to two simultaneous utterances. Each output branch is a reusable transcript
stream. HEAT assigns training references by utterance start time and branch
availability, so a speaker's utterances can appear on different branches within
one meeting. SURT uses internal feature masks to support transcription. The
project evaluates transcript accuracy and streaming behavior.
[SURT 2.0 paper](https://arxiv.org/html/2306.10559)

The existing repository/package names are kept for installation compatibility.

Start with the [current Persian roadmap](docs/PERSIAN_SURT_ROADMAP_FA.md).
The synthetic infrastructure smoke and real English stage 1A passed. The real
Persian mini run `mini-20261119-d` passed the stage 1B technical gate, including
one update, strict reload and the user's auditory confirmation. Its mini
validation/test PI-WER is 100%; useful Persian recognition is not established.
**The technical 1C streaming gate is accepted** for `streamb-20261120-a`:
bounded full-model state, same-context parity, reset/EOF/tail and pre-EOF tokens.
The saved checkpoint has only one Persian update; useful Persian adaptation,
real long-conversation quality and live delivery/endpoint latency remain unproven.
Stage 2's `pilot2-20261202-b` review bundle is now verified: all seven indexed
hashes match, contract tests passed on Kaggle, 64 clips/eight speakers totaling
265.272 seconds were prepared, and the 512-piece BPE used only 32 train sentences.
Unknown token counts are 0/288 train, 1/216 validation and 1/432 test.
**Gate 2 remains OPEN** for MP3 source-integrity review, cross-release speaker-ID
continuity, complete exposure history, reencoded duplicates and historical
transfer accounting. These are preparation/coverage results, not Persian ASR
quality. Technical evidence supports engineering planning; formal acceptance
and training-scale quality/cost remain open.

The independent English LibriCSS run `en-libricss-20261202T211112-b06011` is
**accepted for practical two-branch English recognition** after scoring and the
user's listening review: 28 successful decodes, zero failures, and two nonempty
branches for all 24 overlapping samples. Overall ORC-WER is 21.19%; overlap-only
ORC-WER is 23.97%. This uses reference segmentation and the official Base
checkpoint; it does not establish fixed speaker identities, live streaming,
paper reproduction or Persian quality. Persian gate 2 remains OPEN.

- [Accepted English LibriCSS result and evidence limits](docs/experiments/surt_libricss_eval_review_2026-12-03.md)
- [Independent English LibriCSS reproducibility runbook](docs/KAGGLE_SURT_LIBRICSS_EVAL_RUNBOOK_FA.md)
- [Stage 2 result, evidence limits and project-start decision](docs/experiments/surt_pilot_2_review_2026-12-02.md)
- [Stage 2 bounded pilot data and text runbook](docs/KAGGLE_SURT_PILOT_2_RUNBOOK_FA.md)
- [Stage 2 source/access blockers and versioned data contract](docs/SURT_PILOT_DATA_CONTRACT_FA.md)
- [Accepted 1C-B reproducibility runbook and session restoration](docs/KAGGLE_SURT_STREAMING_1CB_RUNBOOK_FA.md)
- [State, context and EOF contract for 1C-B](docs/SURT_1CB_STATE_CONTRACT.md)
- [Reviewed stage 1B evidence and limitations](docs/experiments/surt_mini_1b_review_2026-11-19.md)
- [Later gated prompts: mini Persian → data → adaptation → evaluation](docs/prompts/PERSIAN_SURT_FOLLOWUPS.md)
- [Download all logs as one archive; what belongs in Git](docs/KAGGLE_SURT_ARTIFACTS_FA.md)
- [Recorded smoke evidence and remaining measurements](docs/experiments/surt_smoke_2026-11-12.md)
- [Successful synthetic-smoke procedure](docs/KAGGLE_SURT_RUNBOOK.md)

## Implementation boundaries

Audio handling, controlled two-source mixtures, split validation, Persian text
utilities, scheduler/state contracts and short-mixture PI-WER are available.
The actual pinned Icefall recipe is the current model-execution path. A compatible
trained native export and the external training backend for this repository's
wrappers are not supplied. Those missing wrappers do not block testing the
upstream pretrained recipe. Mini Persian vocabulary transfer has actual Kaggle
evidence. The 1C-B upstream adapters now have bounded stateful streaming evidence;
held-out Persian ORC-WER, real live delivery and useful Persian quality still need validation.

The old single-stream comparison model, baseline notebook and heuristic-router
artifacts have been removed. Generic VAD/OSD diagnostics are retained outside
the SURT recognition path. Shared device selection lives in `utils/device.py`.

### Hardware and precision

Accepted 1C-B evidence uses one Tesla T4, FP32 and the pinned CUDA environment.
Do not assume multi-GPU availability or enforce an unvalidated FP16 switch.
Later pilot training must measure its own duration, batch, memory and precision
budget on Kaggle. Accumulation or mixed precision requires an explicit, validated
training configuration; small-batch results are not a full-training cost forecast.

## Existing diagnostic notebooks

These are tools from the English-data/native-export scaffold, not a completed
Persian adaptation pipeline or the mandatory order after the smoke run.

| Notebook | Purpose / prerequisite |
| --- | --- |
| `english-streaming-asr.ipynb` | Real English source data and controlled mixtures |
| `notebooks/12_surt_streaming_inference.ipynb` | Asset checks; inference requires a validated compatible native export |
| `notebooks/13_surt_training_evaluation.ipynb` | Data validation; training needs a real external backend |
| `notebooks/14_surt_evaluation.ipynb` | Compare complete identical test sets from valid records |

Notebook setup preserves the installed ML stack and records constraints,
environment and pip freeze. The legacy Icefall smoke uses an isolated Python
3.12/Torch cu121 environment, separate from the reported Python 3.13/Torch
cu128 notebook image. See [environment compatibility](docs/KAGGLE_ENVIRONMENT.md).

## Local checks

Heavy model/data processing belongs on Kaggle. The following are reference
commands for small fixture checks, not instructions to run them automatically;
the current standing instruction requires explicit authorization before tests:

```bash
python3 -m pip install -e '.[dev,audio]'
python3 -m pytest -q
python3 scripts/validate_notebooks.py
python3 -m compileall -q src scripts
```

Historical phase reports and previous environment-change reports are records
of earlier development, not current implementation instructions. Use the
[execution matrix](docs/execution_matrix.md),
[dependency map](docs/phase_dependency_map.md), and
[feasibility audit](docs/PERSIAN_SURT_FEASIBILITY.md) for current boundaries.

## Independent Persian acoustic Phase 1 / reusable FastMSS integration

The December 4, 2026 experiment evaluates the **original English SURT Base**
checkpoint on Persian mixtures, without training or tokenizer changes. This
implementation has received static source/syntax inspection only. Real CV27
acquisition, forced alignment, simulation and model inference remain unexecuted
until the Kaggle workflow supplies evidence. Four-hour production requires the
user's explicit review of all five successful smoke gates; it never starts
automatically. Earlier experiments and Persian gate 2 remain unchanged.

- [Repository audit and plan](docs/experiments/persian_acoustic_phase1_audit_2026-12-04.md)
- [Implementation report and complete change inventory](docs/experiments/persian_acoustic_phase1_report.md)
- [Independent Kaggle cells, five gates and production review](docs/KAGGLE_PERSIAN_ACOUSTIC_PHASE1_FA.md)

Reusable code lives in `src/streaming_asr/simulation/`; the current experiment
lives separately in `scripts/persian_acoustic/` and
`configs/persian_acoustic/phase1.json`. The adapter calls the pinned
[official FastMSS](https://github.com/popcornell/FastMSS) Python simulator with
per-meeting Python/NumPy/Torch seeds and sorted source inputs. It avoids the
upstream recipe's PID-dependent worker seeds. Signal/config reproducibility is
recorded; UUID filenames are not promised to repeat byte for byte.

Installation retains the accepted Torch/torchaudio/k2/kaldifeat/Lhotse stack.
FastMSS and its configuration dependencies use a separate `--no-deps` overlay;
the Persian alignment processor uses a separate environment inheriting that
stack. Both environments must pass dependency checks. Optional RIR/noise assets
are supplied explicitly; this module never downloads augmentation corpora.
FastMSS eagerly imports `pyroomacoustics` even for dry mixtures; the pinned
0.8.6 native extension and pybind11 build dependency are installed in the overlay.
Its Linux/Python 3.12 build must succeed before the audit gate passes.

Input records require a unique `source_id`, `speaker`, finite mono 16kHz WAV
`audio`, its `audio_sha256`, and an `alignment` containing original/normalized
text, original word spans, and every word's start/end/confidence. `source_cutset()`
validates them and constructs Lhotse CutSets. Persian alignment uses a pinned
[Persian XLSR CTC model](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-persian)
and real CTC Viterbi paths, not an English aligner or uniform timestamps. ZWNJ
joins characters within the same mapped word. Unsupported characters, incomplete
paths, low confidence and invalid timestamps are quarantined. No UNK fallback.

On Kaggle, after preparing valid records, the same component can serve a future
larger dataset independently of this phase:

```python
from streaming_asr.simulation.fastmss import source_cutset, simulate

cuts = source_cutset(aligned_records, speech_padding_seconds=0.05)
# Optional duration-comparable turns, preserving complete words:
# from streaming_asr.simulation.segments import segmented_cutset
# cuts = segmented_cutset(aligned_records, maximum_seconds=1.5, padding_seconds=0.05)
receipt = simulate(
    cuts, aligned_records, new_meeting_directory,
    seed=12345, duration=60, target_overlap=0.2,
    boost_overlap_factor=1.5, speakers=2,
    # Optional: hmm_params, reverberate/rirs, add_noise/noise_files.
)
```

Future callers can change speaker count, duration, HMM parameters, overlap
boosting and augmentation assets. The Phase 1 caller enforces exactly two
speakers. Optional aligned speech views retain all words and internal pauses,
remove only leading/trailing context beyond the supplied padding, and record
the original source offset without rewriting source WAVs. The Phase 1 caller
uses these same views for smoke, calibration and production. Calibrate at the
production meeting length, including disjoint-seed validation, before generating a larger collection;
boost factors do not guarantee overlap percentages. Primary overlap is the
union of aligned word intervals per speaker: `D2/T` over the mixture timeline,
`D2/A` relative to total speaker activity, and `2*D2/A` for overlapping
speaker-seconds in two-speaker meetings. Utterance-extent overlap is also recorded.

Phase 1 additionally uses word-boundary fragments with a 1.5-second target to
reduce turn-duration imbalance between source speakers. Every source word
belongs to exactly one candidate fragment; a long single word is never cut to
enforce that target. Internal timing remains unchanged. Receipts retain parent
source IDs, fragment IDs, source offsets, fragment text and per-speaker pool
duration statistics. Fragment sampling changes the original-clip distribution
and does not demonstrate natural conversation dynamics. Acquisition/alignment
can be inherited into a fresh segmentation run with `inherit-prepared`, but
smoke, SURT compatibility and calibration must be checked again.

Each generated meeting contains `input.wav`, both `speaker_N.wav` source
references and transcripts, `cuts.jsonl.gz`, FastMSS integrity receipts and
`meeting.json` with source placements, word times, activity, target/measured
overlap, seed, HMM configuration and hashes. The simulator supplies the reference
WAVs for data preparation and training.
Final audio follows the accepted LibriCSS mono/16kHz/FLOAT/-23 LUFS input contract;
one common loudness gain preserves reference amplitude relationships. Every
production meeting is a resume unit; incomplete attempts remain as evidence.

The Persian generator targets -23 LUFS and checks the FLOAT mixture and all
references together before writing final output. If any target-normalized stream
would reach full scale, all streams receive the same linear attenuation to bring
the largest peak to 0.99. Existing admissible gains are unchanged. No hard
clipping or independent speaker normalization is used; already saturated raw
PCM is rejected. `normalization.json` records requested peaks, gain, attenuation
and the resulting loudness estimate, which can be below -23 LUFS and is labelled
as an estimate rather than an independent measurement. `inherit-production`
supports a new exact-commit run after this policy-only change, retaining sealed
prerequisites, successful calibration and completed production meetings.
New transient raw PCM files are released after validation; `retain_raw=True`
is available when a future caller needs them. Prior run/cache files are preserved.
Source reuse counts distinguish four hours of mixtures from unique source speech.
Outputs and credentials never belong in Git.

Acoustic reports record encoder states, ReLU feature masks, auxiliary CTC
logits/log-probabilities and transducer joiner logits. These diagnostics assess
the numerical behavior of the two transcription branches. The accepted
stateful-streaming protocol and Persian transcript evaluation use their own
inputs and metrics.
[Persian acoustic evidence review](docs/experiments/persian_acoustic_phase1_final_review_2026-12-04.md)

FastMSS academic citation, as supplied by its repository:

```bibtex
@inproceedings{polok2026mindthegap,
  author = {Polok, Alexander and Medennikov, Ivan and Watanabe, Shinji and {\v{C}}ernock{\'y}, Jan and Burget, Luk{\'a}{\v{s}} and Cornell, Samuele},
  title = {Mind the Gap: Impact of Synthetic Conversational Data on Multi-Talker {ASR} and Speaker Diarization},
  booktitle = {Proc. Interspeech},
  year = {2026}
}
```
