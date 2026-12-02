# Persian Streaming ASR with Overlapped Speech — SURT 2.0

The research goal is Persian language adaptation of SURT 2.0 for continuous
recognition of two overlapping voices. Two output channels do not guarantee
persistent speaker identities. The existing repository/package names are kept
for installation compatibility.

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
