"""Score cached PIPs predictions against the same labels as the recovery run."""

import argparse
from pathlib import Path

import numpy as np

from cs302_consensus import write_report
from cs302_robotrack import VIS, records
from cs302_sam_recovery import clip_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Cached reference annotations")
    parser.add_argument("--predictions", type=Path, required=True, help="Cached PIPs predictions")
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for name, clip in records(args.input, args.clips):
        path = args.predictions / f"{name}.npz"
        with np.load(path, allow_pickle=False) as predictions:
            tracks = predictions["tracks"]
            visible = predictions["visibility_prob"] >= VIS
        if tracks.shape != clip["gt"].shape or visible.shape != clip["visible"].shape:
            raise ValueError(f"{path}: prediction dimensions do not match the evaluation labels")
        rows.append({"clip": name, **clip_metrics(clip, tracks, visible)})
    write_report(args.out, {"pips": rows})


if __name__ == "__main__":
    main()
