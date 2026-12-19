# Current execution matrix — Persian SURT

Updated 2026-12-19. The active phase numbers follow [phases.md](../phases.md).

| Entry point | Output | Observed state |
| --- | --- | --- |
| `notebooks/16_persian_surt_tokenizer_kaggle.ipynb` | Persian train-only 500-piece BPE | Built and pinned in `assets/lang_bpe_500_fa/` |
| `docs/KAGGLE_SURT_CV27_PHASE1_FA.md`, notebooks 18 and 20 | Single-speaker adaptation, CTC encoder recovery | Selected CTC encoder at step 17,230 |
| CV27 notebooks 21–28 | RNN-T head transfer and joint training | Seven full joint epochs; strict 467-tensor export compatibility reported |
| CV27 notebooks 29–31 | Model checkpoint and decoder reviews; epoch 8 SpecAugment | B at step 79,386 is a provisional continuation candidate |
| CV27 notebook 32 | Fresh-dev-speaker evaluation | Implemented; results pending in reports |
| `src/streaming_asr/simulation/`, `docs/KAGGLE_PERSIAN_ACOUSTIC_PHASE1_FA.md` | Word-aligned FastMSS mixtures | Historical 240-meeting experiment completed; training corpus preparation is phase 2 |
| Pinned Icefall `egs/libricss/SURT/dprnn_zipformer` | Transfer into full SURT; mixture training with HEAT and auxiliary losses | Planned phase 3 |
| `docs/SURT_1CB_STATE_CONTRACT.md`, Icefall ORC-WER evaluation | Final Persian streaming and multi-talker quality | Planned phase 4; prior technical/English evidence is available |

## Reference paths

- [Historical feasibility evidence](PERSIAN_SURT_FEASIBILITY.md)
- [Current CV27 runbook](KAGGLE_SURT_CV27_PHASE1_FA.md) and [latest experiment reports](experiments/)
- [Kaggle workflow](KAGGLE_WORKFLOW_FA.md) and [artifact retention](KAGGLE_SURT_ARTIFACTS_FA.md)
- Native-export tools (`check_surt_assets.py`, `run_multitalker.py`, `run_streaming.py` and `train_asr.py`) are a separate scaffold. `train_asr.py --validate-only` performs manifest validation. Active model training uses the pinned upstream recipe and experiment scripts.
