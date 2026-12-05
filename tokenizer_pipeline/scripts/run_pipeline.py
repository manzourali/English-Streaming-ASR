"""Run CV27 acquisition, normalization, BPE training, validation and packaging."""
import argparse
from pathlib import Path

import download_metadata
import normalize_transcripts
import package_tokenizer
import train_tokenizer
import validate_tokenizer
from common import DEFAULT_OUTPUT, PipelineError

STAGES = {
    "download": download_metadata.main,
    "normalize": normalize_transcripts.main,
    "train": train_tokenizer.main,
    "validate": validate_tokenizer.main,
    "package": package_tokenizer.main,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--from-stage", choices=STAGES, default="download")
    args = parser.parse_args(argv)
    stages = list(STAGES)
    for name in stages[stages.index(args.from_stage):]:
        STAGES[name](["--out", str(args.out)])


if __name__ == "__main__":
    try:
        main()
    except PipelineError as exc:
        raise SystemExit(1) from exc
