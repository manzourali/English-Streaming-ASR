# Dependency and environment freeze

## Declared environments

The lightweight core is intentionally consistent across the project manifests:

| Purpose | File | Core specification |
| --- | --- | --- |
| Installable package | `pyproject.toml` | Python `>=3.10`, NumPy `>=1.23`, PyYAML `>=6.0` |
| Developer/test install | `requirements.txt` | Core plus pytest `>=7.0` |
| Local approximation of supplied Kaggle image | `environment.yml` | Python 3.13, NumPy 2.1.3, PyYAML, pytest; no GPU stack |

Optional audio and data packages are separated from the lightweight core. The executed Persian training recipe uses the isolated Kaggle Icefall environment with source and dependency pins in `configs/surt_base/` and `configs/surt_cv27_phase1/`. Follow the [CV27 training runbook](KAGGLE_SURT_CV27_PHASE1_FA.md) for exact dependency versions and precision. The lightweight package manifests serve development and diagnostic tooling.

## Capturing an executed environment

`configs/kaggle_environment.json` transcribes the user-supplied
`kaggle_env_info.md`; it is a reference snapshot, not an executed lockfile.
The generic scaffold notebook setup constrains installed ML/audio
package versions dynamically. The active CV27 training notebook uses its
pinned, isolated recipe environment. Resolver conflicts stop setup. Each notebook saves these actual
constraints, a complete pip freeze and a timestamped environment report.
See [Kaggle environment compatibility](KAGGLE_ENVIRONMENT.md).

Reference audit commands (execution requires the applicable user authorization):

```bash
python3 scripts/check_environment.py --json
python3 scripts/audit_artifact.py --write
```

The audit report records Python/platform, Git revision/worktree state, and SHA-256 hashes of the core configuration and dependency files. A full empirical report must archive that generated report together with the exact external model/runtime package versions, CUDA/GPU details, checkpoint hashes, and data-manifest hashes.
