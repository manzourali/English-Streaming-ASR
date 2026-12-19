# Research artifact checklist — Persian SURT 2.0

Status as of 2026-12-19.

| Area | State |
| --- | --- |
| Source code and experiment configs | Current Phase 1 implementation and pins are in Git |
| Persian BPE | Built and pinned in `assets/lang_bpe_500_fa/` |
| Data and split provenance | CV27 preparation and run reports available; final mixture/test provenance to record |
| Training checkpoint provenance | CTC and RNN-T reports through epoch 8 include hashes; complete private recovery bundles used for continuation |
| Full Persian SURT checkpoint | Planned phase 3 |
| Final overlapped-speech evaluation | Planned phase 4; protected test data, ORC-WER and per-condition reports |
| Final streaming evaluation | Planned phase 4, using the existing state contract and separate compute/delivery/endpoint measurements |
| Environment and resource evidence | Per-run pins and observed Kaggle reports; record the final configuration |
| Reproducibility and privacy | Keep small aggregate reports and hashes in Git; private data and weights in private storage |
| License and citations | Record the licenses, corpus terms and citations applicable to the selected final artifacts |
| Thesis synthesis | Integrate the final evaluation and evidence limitations in the research report |

[Artifact retention](KAGGLE_SURT_ARTIFACTS_FA.md) · [Reproducibility guide](reproducibility.md)
