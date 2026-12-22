# Persian Streaming ASR with Overlapped Speech — SURT 2.0

The research goal is to adapt SURT 2.0 for continuous Persian transcription with
up to two simultaneous utterances. Each output branch is a reusable transcript
stream. HEAT assigns training references by utterance start time and branch
availability, so a speaker's utterances can appear on different branches within
one meeting. SURT uses internal feature masks to support transcription. The
project evaluates transcript accuracy and streaming behavior.
[SURT 2.0 paper](https://arxiv.org/html/2306.10559)

The existing repository/package names are kept for installation compatibility.

## Current training status (2026-12-22)

The researcher and academic supervisor concluded the initial feasibility phase.
The active research model is SURT 2.0. Phase 1 adapted its Base-compatible
single-speaker recognizer using a fixed 500-piece Persian BPE, CTC encoder
training, frozen-encoder RNN-T head training, and joint recognizer training.
The original official CV27 train split contains 30,411 clips from 206 speaker
IDs (32.25 hours). Cell 33C added 9,485 eligible recordings from 55 new speaker
IDs. Cell 35 completed four passes over the expanded 39,896 clips (40.62 hours).

On the fixed 2,048-clip dev panel (763 speaker IDs), the best measured endpoint
is expanded pass 3, step 100,362, with greedy WER 55.54% (7,614/13,710).
The latest checkpoint is step 109,881 from pass 4, with dev WER 56.13% and the
best small-validation greedy WER of 44.58% (703/1,577). Both full checkpoints
and their private recovery bundles are retained for review. Cell 36 enables
manual audio/transcript review and Persian half-space scoring diagnostics.
The researcher has approved the bilingual continual fine-tuning design proposed
with their supervisor. The new study starts from the official English checkpoint.
Four speech groups have been selected. Dataset preparation, bilingual tokenizer
construction and the original-model baseline precede training. The initial plan
uses four duration-weighted stages from 80/20 English/Persian to 50/50, with
optional further stages subject to validation and English retention. The official
test remains reserved for final evaluation.

- [Approved bilingual continual fine-tuning guide](docs/PERSIAN_SURT_CONTINUAL_FINETUNING_FA.md) and [dataset/tokenizer static review](docs/experiments/surt_cft_dataset_tokenizer_review_2026-12-22.md)
- [CFT dataset preparation in Kaggle (Notebooks 37–39)](docs/KAGGLE_SURT_CFT_DATA_PREPARATION_FA.md)
- [Consolidated experiment results and selected checkpoint registry](docs/experiments/surt_cv27_phase1_status_2026-12-22.md)
- [Active fine-tuning phases](phases.md) and [Persian roadmap](docs/PERSIAN_SURT_ROADMAP_FA.md)
- [Current CV27 training runbook](docs/KAGGLE_SURT_CV27_PHASE1_FA.md)
- [Fixed Persian BPE](assets/lang_bpe_500_fa/README.md) and [tokenizer pipeline](tokenizer_pipeline/README.md)
- [CTC encoder adaptation](docs/experiments/surt_cv27_ctc_full_2026-12-18.md) and [RNN-T transfer](docs/experiments/surt_cv27_rnnt_transfer_2026-12-18.md)
- [Epoch 8 SpecAugment evidence](docs/experiments/surt_cv27_rnnt_specaugment_2026-12-18.md) and [fresh-dev review notebook](notebooks/32_persian_surt_cv27_dev_review_kaggle.ipynb)
- [Kaggle artifact retention and recovery](docs/KAGGLE_SURT_ARTIFACTS_FA.md)

## Fine-tuning pipeline

1. Adapt the single-speaker Persian recognizer with the SURT Base architecture
   and audited bilingual vocabulary in the new continual fine-tuning study. Select its checkpoint on validation/dev using both languages.
2. Prepare word-aligned, speaker/source-disjoint Persian mixtures with measured
   overlap, source references and recipe-compatible targets using FastMSS.
3. Transfer the selected recognizer into full SURT and fine-tune on Persian and English replay
   mixtures using the pinned Icefall recipe, HEAT assignments and its RNN-T,
   mask-estimation and encoder-CTC losses.
4. Evaluate multi-talker Persian transcript quality with ORC-WER and measure
   stateful streaming behavior, compute RTF, live delivery and endpoint latency.

The project uses the actual pinned Icefall model-execution path. Generic
native-export wrappers remain a separate integration scaffold. Reusable audio,
mixture, Persian text, manifest, state and metric utilities live in
`src/streaming_asr/`. Training orchestration and experiment pins live in
`scripts/surt_cv27_phase1/` and `configs/surt_cv27_phase1/`.

## Kaggle execution

| Notebook(s) | Purpose |
| --- | --- |
| 15 | Completed Persian acoustic experiment using the original English model |
| 16 | Build the fixed Persian BPE |
| 17 | Historical tokenizer-swap diagnostic |
| 18, 20 | Single-speaker CV27 adaptation and CTC recovery |
| 21–28 | RNN-T head transfer and joint recognizer training through epoch 7 |
| 29–31 | Checkpoint and decoding review, then epoch 8 SpecAugment experiment |
| [32](notebooks/32_persian_surt_cv27_dev_review_kaggle.ipynb) | Evaluate checkpoints on fresh CV27 dev speakers |
| Cells 33, 33B, 33C | Review errors, inventory validated audio, and prepare added training clips |
| Cell 34 | Prepared speed-perturbation control, deferred |
| Cell 35 | Four completed expanded-data passes |
| Cell 36 | Manual inspection of saved Dev audio and predictions |

The original data/native-export scaffolds are notebooks 11–14. Consult the
[notebook guide](docs/KAGGLE_NOTEBOOK_GUIDE.md) and the experiment's own pins for
setup. The phase 1 training configuration uses the isolated pinned Icefall
stack on Kaggle. Preserve its precision and runtime versions. Local work is
limited to editing and static inspection. Tests, dependency installation,
model/audio processing, data acquisition and training follow the authorization
and execution rules in [AGENTS.md](AGENTS.md).

## Earlier technical evidence

The historical feasibility studies provide evidence for strict loading of the
English Base checkpoint, one Persian mini update and reload, bounded stateful
streaming, and the pilot data pipeline. The [feasibility record](docs/PERSIAN_SURT_FEASIBILITY.md)
retains their scope and limitations. The independent English LibriCSS study
reported ORC-WER of 21.19% on 28 reference-segmented samples using the original
Base checkpoint. [LibriCSS review](docs/experiments/surt_libricss_eval_review_2026-12-03.md)

## Reusable Persian mixture preparation (FastMSS)

The December 4, 2026 acoustic experiment generated 240 meetings (about four
hours of mixtures) from 32 real clips of five speakers, with controlled measured
word overlap. All meetings completed the original English SURT acoustic
protocol without numerical failures and without changing model weights. This
provides the reusable data-generation path for the upcoming overlapped-Persian
training phase. Source reuse and training-scale data diversity must be recorded.

- [Acoustic experiment and results](docs/experiments/persian_acoustic_phase1_final_review_2026-12-04.md)
- [Reusable implementation report](docs/experiments/persian_acoustic_phase1_report.md)
- [Historical Kaggle production runbook](docs/KAGGLE_PERSIAN_ACOUSTIC_PHASE1_FA.md)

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
Its Linux/Python 3.12 build is part of the pinned simulator environment.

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
boosting and augmentation assets. The acoustic experiment caller enforces exactly two
speakers. Optional aligned speech views retain all words and internal pauses,
remove only leading/trailing context beyond the supplied padding, and record
the original source offset without rewriting source WAVs. The acoustic experiment caller
uses these same views for smoke, calibration and production. Calibrate at the
production meeting length, including disjoint-seed validation, before generating a larger collection;
boost factors do not guarantee overlap percentages. Primary overlap is the
union of aligned word intervals per speaker: `D2/T` over the mixture timeline,
`D2/A` relative to total speaker activity, and `2*D2/A` for overlapping
speaker-seconds in two-speaker meetings. Utterance-extent overlap is also recorded.

The acoustic experiment additionally uses word-boundary fragments with a 1.5-second target to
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
