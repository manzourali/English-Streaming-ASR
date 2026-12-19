# Active dependencies — Persian SURT fine-tuning

Updated 2026-12-19. Initial feasibility has concluded. Phase 1 is in progress
through adaptation of the Persian single-speaker recognizer. Notebook 32
implements fresh-dev checkpoint evaluation following epoch 8.

```mermaid
flowchart TD
    A[CV27 Persian train and fixed BPE] --> B[SURT Base-compatible encoder adaptation via CTC]
    B --> C[RNN-T head training on frozen encoder]
    C --> D[Joint Persian recognizer fine-tuning]
    D --> E[Dev evaluation and checkpoint selection]
    A --> F[Speaker-disjoint word-aligned Persian mixture preparation]
    E --> G[Transfer recognizer into full SURT]
    F --> H[Fine-tune full SURT on Persian mixtures]
    G --> H
    H --> I[Independent Persian ORC-WER and stateful streaming evaluation]
    I --> J[Thesis results and reproducibility artifacts]
```

The earlier FastMSS and 1C-B streaming implementations are reusable technical
resources for phases 2–4. Refer to the [active phases](../phases.md),
[roadmap](PERSIAN_SURT_ROADMAP_FA.md) and [CV27 training runbook](KAGGLE_SURT_CV27_PHASE1_FA.md).
