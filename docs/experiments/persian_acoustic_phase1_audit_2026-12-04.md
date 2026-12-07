# Persian acoustic Phase 1 — repository audit and implementation plan

Audit date: 2026-12-04. This is a new independent experiment, not acceptance
of Persian adaptation gates 1B/1C/2. The new user request authorizes implementation
and a bounded smoke workflow; production remains subject to review of five gates.

## Existing structure inspected

| Area | Existing implementation / finding |
| --- | --- |
| Accepted English inference | `scripts/surt_libricss_eval/inference.py`: strict original checkpoint loading, `decode()`, two feature masks, shared Zipformer, optional LSTM branch tying, modified beam search=4 |
| English preprocessing | `scripts/surt_libricss_eval/pipeline.py`: SDM channel 0, mono float waveform, 16kHz, pinned Lhotse loudness normalization to -23 LUFS; KaldifeatFbank defaults, 80 bins; no x32768 |
| Original source and model | Icefall `f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1` and the English SentencePiece Unigram tokenizer (500 pieces) are identified by the source and asset hashes in `configs/surt_base/pins.json` and `configs/surt_libricss_eval/pins.json`. |
| CV27 API | `scripts/surt_pilot/access.py`: `Probe`, empty authenticated POST, safe metadata allowlist, URL retained only in memory; `clean_key()` |
| Bounded transport | `scripts/surt_pilot/acquire.py`: `RangeReader`, exact 206/Content-Range/length validation, cache block SHA256, persistent charged-byte ledger; `ScanLimit` and complete bounded `metadata_snapshot()` |
| Previous acquisition | `scripts/surt_pilot/cache_subset.py`, pilot-v1 configuration and evidence: sequential gzip prefix; 256MiB cumulative cap; existing cache must be retained. No clip-addressable API established |
| Reports and runs | `docs/experiments/`, `outputs/`; accepted LibriCSS and earlier Persian reports are historical evidence and stay intact |
| Environment/notebooks | `scripts/surt_base/`, `scripts/surt_libricss_eval/env.sh`, existing notebook phases and runbooks: pinned Python 3.12.10 / Torch 2.3.1 cu121 / k2 / kaldifeat / Lhotse 1.33; Linux/Kaggle execution |
| Shared utilities | Existing text normalization is training-oriented and adds dependencies/numeric expansion. Alignment needs a separate reversible word mapping and strict rejection of unsupported text |

No AGENTS.md was found. Git working tree was clean at initial inspection.
`master_prompt.md` requires Kaggle-only tests/audio/model execution and user-owned
commits/pushes. No local experiment, test, install, model or dataset download is
part of this implementation. Small official upstream source files were inspected.

## Independent implementation plan

1. Add reusable `streaming_asr.simulation` code for validated source CutSets,
   deterministic per-meeting FastMSS calls, measured activity overlap, paired
   references, common loudness gain, validation and reproducibility receipts.
2. Add `scripts/persian_acoustic` for immutable runs, the existing CV27 reader
   with bounded 429 backoff, Persian CTC forced alignment, calibration/smoke,
   original English inference diagnostics and a five-gate review bundle.
3. Keep production a separate command requiring all five successful gates and
   explicit review of their sealed artifact hashes. No automatic smoke-to-full
   transition, no train/validation/test splits and no tokenizer changes.
4. Add independent configuration, Kaggle cells, tests for the new contracts,
   and a dedicated report. Append a README section only.

## Technical risks and stop conditions

- CV27's 11,236,660,956-byte tar.gz is sequential. Selected source audio can be
  much smaller than archive bytes traversed. A bounded request is not random clip
  access. Stop at the existing cumulative transfer limit; never fetch the archive
  to reach an unavailable selected clip. Reusing the available source pool across
  meetings is allowed only with recorded reuse statistics, not a claim of four
  hours of unique source speech.
- Source checksums validate copied bytes, not corpus authenticity or the full
  archive SHA256. MP3 duration discrepancies from the previous pilot remain open;
  decode actual samples and record reported-vs-decoded durations separately.
- Alignment backend: Persian XLSR CTC
  `jonatasgrosman/wav2vec2-large-xlsr-53-persian`, pinned revision
  `234714078a1398a9db88194c5a40fefe6f376dc1`. It was trained on Persian CV6.1,
  not an English aligner. CTC Viterbi alignment must cover every supported target
  character and pass confidence/boundary checks. Its timing reliability on CV27
  remains an empirical smoke gate. No uniform or utterance-only timestamps.
- FastMSS source pin: `43cdb64fe9ffd2b1b844009ab8ad7eaf7cd1fd80`.
  Use its Python simulator directly; upstream multiprocessing seeds include PID,
  so deterministic per-meeting seeds are applied in this adapter. Simulator
  duration is a lower target and may overshoot; report measured output duration.
- Feature masks are not waveforms. The original CTC head ends in LogSoftmax;
  capture the preceding Linear logits separately. Joint statistics come from
  actual beam search calls. Finite tensors do not establish Persian recognition.
- Accepted LibriCSS inference is whole-file decoding with bounded-context
  settings, not live incremental delivery. Consecutive output-window statistics
  must not be presented as a fresh streaming-state equivalence experiment.

## Execution status

Repository audit: completed. CV27 API/audio, forced alignment, FastMSS real sample
and original SURT real sample: **not executed in this local session**. Kaggle
credentials/GPU runtime are unavailable here. Full four-hour generation: **not
authorized until the user reviews and approves all five successful smoke gates**.

References: [FastMSS](https://github.com/popcornell/FastMSS),
[Persian model card](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-persian).
The final change inventory and implementation status are in
`docs/experiments/persian_acoustic_phase1_report.md`.
