"""Convert original BraTS 2020 volumes and reserve a patient-level holdout."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guided_diffusion.brats_volumes import prepare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected_patients", default=369, type=int)
    parser.add_argument("--seed", default=2020, type=int)
    args = parser.parse_args()
    prepare(args.source, args.output, args.expected_patients, args.seed)
