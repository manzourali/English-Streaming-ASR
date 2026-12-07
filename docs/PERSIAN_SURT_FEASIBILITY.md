# Persian SURT feasibility — current evidence and open gates

Updated 2026-12-02. The current research target is Persian language adaptation
of SURT 2.0 for streaming transcription with up to two simultaneous
utterances. The model's two transcript branches are reusable across speaker
turns. The [roadmap](PERSIAN_SURT_ROADMAP_FA.md) and
[stage prompts](prompts/PERSIAN_SURT_FOLLOWUPS.md) define the next gated work.
Stages 1A, 1B and technical 1C are accepted. Stage 2 data/audio/tokenizer execution is verified from the `pilot2-20261202-b` review bundle: seven hashes match, Kaggle contract tests passed, 64 clips/eight speakers and 265.272 measured seconds were prepared. Its formal gate remains OPEN with five identified evidence blockers. See the [stage 2 review and project decision](experiments/surt_pilot_2_review_2026-12-02.md).

## What passed

The user ran the pinned Kaggle synthetic fixture procedure. The supplied
decode log shows CUDA checkpoint loading, all 12 scored groups and `Done!`;
the user separately confirmed checkpoint reload, one optimizer step and finite
saved tensors. This establishes infrastructure execution on synthetic tones.
The complete artifact archive and its hashes have not been reviewed locally.
See [recorded evidence](experiments/surt_smoke_2026-11-12.md).

Gate 1A is now accepted: all 44 review-package hashes match, the official Base
checkpoint loaded strictly, and both English clips plus their mixture decoded.
The user confirmed auditory/reference/two-branch review on 2026-11-13.
Bounded clean PI-WER counts: 0/8, 1/12; mixture: 4/20. See the
[1A review and 1B preparation record](experiments/surt_mini_1b_preparation_2026-11-13.md).

Stage 1B's technical gate is accepted for `mini-20261119-d`: genuine recipe
loss/backward/update, semantic vocabulary transfer, changed weights and strict
reload have saved evidence. The user confirmed eight clean references and four
complete mixtures on 2026-11-19. See the [review](experiments/surt_mini_1b_review_2026-11-19.md).
Mini validation/test PI-WER is 100%; held-out tokenizer coverage is incomplete.
This is structural feasibility, not learned Persian accuracy.

Stage 1C is technically accepted after review of `streamb-20261120-a` at
`outputs/streamb-20261120-a/`, project commit
`ca2c3be77e214f383e5fef841a01f008642b2cc1`. Eight saved upstream source hashes
match 1C-A, dependencies retain their pins, and 1B inputs remained unchanged.
Three native GPU tests passed (38.477s), including 21 boundary prefixes and a
120s repeated-real-audio storage stress; three real kaldifeat tests also passed.

- Same-context full-mixture parity: max mask error 9.536743e-6; final tensor
  error 7.688999e-6, within the unchanged atol=2e-4, rtol=1e-4 contract.
- Ordered branch IDs and token frame indices match the reference and packet
  partitions. Reset, repeated EOF and EOF on the last packet passed.
- For 444 features, 96 encoder frames preceded EOF and 13 were flushed at EOF,
  totaling the expected 109. Branch tokens appeared at received audio times
  0.7s and 2.0s, before the 4.436s file ended.
- Acoustic storage at aligned stress checkpoints stayed at 2,515,808 bytes;
  measured peak was 2,534,112 bytes (2.42 MiB). Repetition tests storage, not
  recognition of a real long conversation.
- One Tesla T4, FP32, two warmups/five measurements, CUDA synchronization:
  median compute RTF 0.230645, allocated peak 289.02 MiB, reserved 432 MiB.
  These are inference measurements, not full-training memory/cost estimates.
- First nominal acoustic context is 647.5ms. With 100ms packets, first output
  follows 700ms received audio; simulated readiness is about 764ms. Block-anchor
  simulated delays span 723–804ms. Live delivery and endpoint remain unmeasured.

`result.json` now records the authorized post-run review as `ACCEPTED_TECHNICAL`;
`result.before-review.json` preserves the original `REVIEW_REQUIRED` result and
its hash is included in the review. Raw logs and measurements are unchanged.
The initial restore attempt lacked `features/train.jsonl.gz`; a later restore
succeeded. Three nonblocking Git messages also remain in the native cell log;
explicit revision/hash checks and the experiment completed successfully.

The checkpoint still contains just **one saved Persian training update**.
Seven 1C-A resource-probe updates were disposable and did not change that
checkpoint. Most new vocabulary rows were newly initialized in 1B. Outputs
«ست» and «ویی» are compatible with this minimal training; they establish neither
useful Persian recognition nor the impossibility of successful adaptation.

## What has not passed

| Gate | Remaining evidence |
| --- | --- |
| Useful Persian recognition | Controlled adaptation beyond the accepted one-step mini; coverage and independent quality evidence |
| Live deployment and long-conversation quality | Technical bounded streaming passed; measured microphone/network/endpoint latency and real long-conversation evaluation remain |
| Training-scale resource feasibility | 1C-A short-batch resource probe and 1C-B inference measured; pilot-training and larger-scale costs still need evidence |
| Thesis quality | Controlled data simulation/adaptation and held-out ORC-WER, not tone WER |

**Decision: technical execution has sufficient evidence to inform engineering project planning; formal stage 2 acceptance and Persian quality/cost feasibility remain open.** Stopping initial feasibility at stage 2 is a project-planning boundary, not proof of learned accuracy. The user wants planning after stage 2 completion; do not silently treat successful cells as formal acceptance.
The technical streaming gate is closed as accepted under its same-context B=1
protocol; the overall Persian quality/cost feasibility decision remains open.

## Existing scaffold and limits

The package contains audio streaming, features, two-source mixture manifests,
validation, a generic training/backend interface, optional Persian text/BPE
utilities, and native TorchScript composition for externally supplied exports.
It does not itself supply the trained model, full pruned-RNN-T training recipe,
Persian language adaptation or compatible native exporter. Use the pinned
upstream Icefall recipe for the next baseline/model work; lack of a local
native export must not block the real-English gate.

The existing `icefall_adapter` exports metadata, not validated recipe features
and clean-source mask targets. `train_asr.py --validate-only` validates records
without optimization. The local NumPy streaming feature profile has not been
shown equivalent to the checkpoint's recipe features. Short-mixture PI-WER is
available; continuous-conversation ORC-WER integration remains separate.

Optional Persian utilities:

```bash
python3 -m pip install -e '.[persian]'
python3 scripts/persian_tokenizer.py normalize train.raw.txt train.txt
python3 scripts/persian_tokenizer.py normalize valid.raw.txt valid.txt
mkdir -p data/persian
python3 scripts/persian_tokenizer.py train train.txt data/persian/bpe --vocab-size 500
python3 scripts/persian_tokenizer.py coverage data/persian/bpe.model valid.txt
```

These commands do not integrate a Persian model. Train vocabulary only on
training text; inspect blank/unknown IDs, lexical preservation, OOV and the
selected recipe's required vocabulary files. Preserve Latin script in mixed
text. Current normalization needs optional Hazm/num2words; installation in the
selected Python environment must be checked rather than assumed. Ambiguous
numbers/dates need a declared spoken-form policy.

Reusing an English checkpoint requires vocabulary-aware inspection, even when
matrix sizes happen to match. Report every reused, remapped and reset tensor;
reset incompatible optimizer state. Verify HEAT assignment, source timing,
mask loss, auxiliary CTC and their actual CLI semantics against the exact
pinned source. Do not replace them with dummy losses or silently skip weights.

For full data, enforce speaker/clip-disjoint splits before augmentation.
FastMSS currently documents word-aligned source inputs, so alignment or an
explicit validated input adaptation is needed beyond simple clip mixtures.
Source selection, augmentation budget and test data must be controlled when
comparing simulators. See the [roadmap sources](PERSIAN_SURT_ROADMAP_FA.md).

## Stage 2 result and next decision

The user reports cell 5 success for `pilot2-20261202-b`. Locally inspected cell 6
logs show 32 train sentences, a frozen 512-piece BPE and unknown counts of
0/288 train, 1/216 validation (0.463%), 1/432 test (0.231%). These are token
coverage statistics on a tiny availability-biased sample, not ASR quality.
No test-driven tokenizer changes are authorized. New token IDs still require
semantic checkpoint transfer inspection, regardless of equal vocabulary size.

The reviewed run b bundle verifies 64 selected clips/eight speakers from 5751
complete cached members with zero fresh network bytes/API/storage calls and an
unchanged ledger. Audio totals 265.272 seconds, no exclusions: train 32 clips,
four speakers, 129.096s; validation 16/two/57.144s; test 16/two/79.032s. All
64 MP3s have reported-versus-decoded length discrepancies requiring integrity
review. No Latin words occur in the sample; code-switching has not been tested.
Held-out text has one round-trip failure per split. Preserve the frozen BPE.

All seven indexed artifact hashes match. The two test-suite hashes and config
match recorded commit `5ed5330da80152f0f3d1c24e9e5e68bce73a8461`.
The original small JSON evidence is retained under
`docs/experiments/evidence/pilot2-20261202-b/`. Private audio/manifest contents
and PRIVATE restart restoration have not been independently reviewed here.

The five exact OPEN blockers are MP3 source integrity, cross-release speaker-ID
continuity, completeness of exposure history, reencoded/trimmed duplicates and
historical transfer accounting. The last is a lower-bound accounting limitation,
not proof of data corruption or leakage. The others cannot be silently waived
for an independent test claim. `status.json` is the initialization snapshot;
its obsolete pending text must not replace final summaries/result.json.

See the [stage 2 review](experiments/surt_pilot_2_review_2026-12-02.md) for log
hashes, evidence limits and the decision sequence. First review the remaining
stage 2 evidence; then finalize scope, acceptance metrics, validation-only
selection, bounded training budget, vocabulary transfer and data supply in a
project kickoff plan. No numeric quality or full-training cost guarantee follows
from these data. Later adaptation/evaluation can be project work rather than
an unbounded extension of the initial feasibility phase.

No stage 3 mixtures, FastMSS or new acoustic-model training has started. Full
corpus download remains abandoned in the current scope. Local work remains
source/report inspection only; execution, tests and audio processing are Kaggle-only.
