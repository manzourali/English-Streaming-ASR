# SURT 2.0 training compatibility

The selected training strategy is fine-tuning through the pinned Icefall
single-speaker and full SURT recipes. The model's recognition backbone is
shared by the single-speaker Base-compatible recognizer and the recognizer in
full SURT. Current results use the released English SURT Base as the warm start
for Persian adaptation. See the [CV27 training runbook](KAGGLE_SURT_CV27_PHASE1_FA.md).

| Compatibility item | Project status |
| --- | --- |
| Recipe/runtime | Pinned Icefall `f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1` for the current CV27 experiments; exact sources, hashes and environment in the configs/runbook |
| Checkpoint | Released English Base warm start; audited recognizer transfer, semantic token-ID mapping and strict reload |
| Tokenizer | Fixed Persian BPE, 500 pieces, trained solely on CV27 train text; special-token and hashes recorded |
| Single-speaker training | CTC encoder adaptation, fixed-encoder RNN-T-head training and joint RNN-T training through eight full joint epochs |
| Transfer to full SURT | Strict load of 467-tensor export into compatible receiver reported; mixture training is phase 3 |
| Full SURT objective | Native HEAT targets, RNN-T loss, mask-estimation and encoder-CTC auxiliary losses from the configured upstream recipe |
| Precision/optimizer | Configured FP32 runtime; later single-speaker runs restore ScaledAdam and Eden states |
| Streaming | Historical 1C-B full-model bounded-state evidence; adapted Persian full-checkpoint evaluation remains a later phase |
| Checkpoint resume | Complete private training checkpoints with optimizer/scheduler/RNG state; hashes and restoration defined by experiment config |

The generic `ExternalSurtTrainingBackend` and native-export wrappers remain
separate integration scaffolds. The actual experiment implementation is in
`scripts/surt_cv27_phase1/`; configs are in `configs/surt_cv27_phase1/`.
Follow the real Icefall model path for further fine-tuning.

[Active phases](../phases.md) · [SURT 2.0 paper](https://arxiv.org/abs/2306.10559) · [CTC/RNN-T transfer review](experiments/surt_cv27_rnnt_transfer_2026-12-18.md)
