# SURT CV27 Phase 1 — technical one-step review

Reviewed on 2026-12-11. Kaggle attempt `cv27-p1-technical-step1`, using the one-step protocol at checkout `e59c95f4ec7c5f157bb3324f833c2850ad0f8bed`. The user reported that the fit shell cell exited with status 0. Fit recorded one optimizer update and one durable step from the audited SURT Base warm start.

## Data and scope

The official CV27 Persian archive and train TSV matched their pinned hashes. The preparation attempt `cv27-p1-tsv-retry-01` inspected 51,920 clips and reused the mounted archive with zero corpus bytes downloaded in that attempt. The preparation counts before freeze were 30,411 eligible train clips, 10,754 eligible validation clips, and 10,755 eligible test clips. Preparation excluded one invalid dev reference. The candidate manifest SHA-256 was `ede7bf6366ae9692035a8de99d18ec19fa90d4a2bd903f4d0ba583cf209f56f1`.

The user verified the three pinned mini ledger files in Kaggle. The exact overlap precheck found 219 validation and 255 test candidate rows with known mini speaker hashes and 598 matched clip anchors with equal speaker hashes. The technical freeze applies the known exact exclusions. Prior exposure beyond those ledgers, population-level continuity of anonymous speaker IDs across releases, re-encoded or trimmed duplicates, full independent MP3 integrity, and complete historical transfer accounting remain open. The separate FFmpeg precheck matched libsndfile sample counts on all 48 checked clips.

## Recorded results

| Metric on the same 256 validation clips | Step 0 | Step 1 |
| --- | ---: | ---: |
| WER | 106.79% (1684 / 1577 words) | 105.45% (1663 / 1577 words) |
| CER | 91.17% (5717 / 6271 characters) | 92.01% (5770 / 6271 characters) |
| Mean combined loss per clip | 328.5401 | 327.4375 |

The update used four eligible train clips. The combined train loss sum was 739.9990 and the gradient norm before clipping was finite at 7804.0688. The recorded maximum change in `encoder.encoder_embed.conv.0.weight` was 0.0001008511. The logged durable checkpoint was `fit/step-000001.pt`. The implementation marks a step durable after strict serialized reload and equality checking. The review used the aggregate fit report and shell log. The checkpoint binaries were not independently loaded during this review.

Fit reported 58.723 seconds elapsed and 426,098,176 peak GPU bytes allocated. The two validation runs accounted for 53.907 seconds. Training update latency was not isolated in this attempt. Test remained reserved. A complete train epoch, resume execution, experimental epoch handoff, and quality acceptance remain separate outcomes. The next protocol and its output locations are documented in the [Kaggle runbook](../KAGGLE_SURT_CV27_PHASE1_FA.md).

## Reviewed evidence digests

| File | SHA-256 |
| --- | --- |
| `data-audit.json` | `ee6a709ba1d4a1f6be887e61f937fa445fac7ed28b3dd276d23a5b433cddaed6` |
| `fit.json` | `fca99eb7321517f6b87de9cb61a2efd6bb39c1e7432559e95a7e37f71037cb71` |
| `08-fit.BgmsAt.log` | `f789d03ab5e1773d425801e27485be4ee268e3b54140d68c20d2bfd33423a6dc` |
