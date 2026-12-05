"""Run CoTracker3 through the official evaluator and export its source-pixel tracks."""

import argparse
from pathlib import Path
import sys

from robotrack import evaluate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cs302_robotrack import SIZE, make_base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    evaluate.add_arguments(parser)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--mode", choices=("online", "offline"), required=True)
    args = parser.parse_args()
    track = make_base(args.repo, args.mode, "cuda")
    evaluate.run(args, track, SIZE, f"cotracker3_scaled_{args.mode}")


if __name__ == "__main__":
    main()
