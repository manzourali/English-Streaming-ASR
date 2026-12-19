# Datasets — Persian SURT 2.0

## Active training corpus

Common Voice Scripted Speech 27.0 Persian (`cv-corpus-27.0-2026-09-11`) from
Mozilla Data Collective is the active source. The [fixed Persian 500-piece BPE](../assets/lang_bpe_500_fa/README.md)
was trained solely on normalized `train.tsv`. The joint single-speaker RNN-T
runs use 30,411 eligible train clips from 206 speakers (about 32.25 hours).
A fixed 256-clip validation subset from 194 speakers has been used for
checkpoint selection. Notebook 32 builds a fresh dev sample with known
speaker/source/exposure exclusions. The official test remains reserved.
See the [CV27 runbook](KAGGLE_SURT_CV27_PHASE1_FA.md).

Record the corpus release, archive/member hashes, normalization, speaker/source
splits, measured duration and exclusions. Known uncertainties in MP3 integrity,
cross-release speaker continuity, exposure completeness, re-encoded/trimmed
duplicates and historical accounting must be reflected in the interpretation
of independence and reproducibility. Exclude known overlaps with prior
train or development exposure. Keep private audio and transcripts in approved
private storage under the corpus terms.

## Persian overlap training and evaluation data

Prepare separately split source pools before mixing. The pinned FastMSS adapter
accepts word-aligned recordings and preserves text, source timing and measured
speaker overlap. Training mixtures carry the aligned source features and
references needed for the native SURT recipe's HEAT and auxiliary losses.
The earlier acoustic experiment generated 240 meetings from 32 clips and five
speakers, using approximately 110.28 seconds of unique recordings. The training
corpus is a subsequent activity with its own source diversity and split report.
See the [FastMSS review](experiments/persian_acoustic_phase1_final_review_2026-12-04.md).

Use held-out references for ORC-WER and report measured overlap categories.
A real conversational evaluation requires properly referenced real conversation
recordings. Report source reuse and synthetic meeting provenance.

## Historical datasets

The unofficial CV22 Persian mini subset and the English LibriCSS/LibriSpeech
experiments are historical technical data. Earlier exposed speakers, sources
and duplicates are relevant to final Persian split protection. See the
[feasibility evidence](PERSIAN_SURT_FEASIBILITY.md).
