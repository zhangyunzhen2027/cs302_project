"""Calibrate and evaluate the three-tracker agreement method."""

import argparse
import json
from pathlib import Path

import numpy as np

from cs302_consensus import THREE_MODELS, consensus, metrics, prediction_models, summarize, write_report
from cs302_robotrack import VIS, read_names


def inputs(args):
    for name in sorted(read_names(args.clips)):
        with np.load(args.cache / f"{name}.npz", allow_pickle=False) as saved:
            models = prediction_models(saved)
            selected = [models.index(model) for model in THREE_MODELS]
            tracks = saved["tracks"][selected]
            confidence = saved["confidence"][selected]
            labels = {key: saved[key] for key in ("gt", "visible", "query_frames")}
        yield name, labels, tracks, confidence


def calibrate(args):
    choices = [(radius, prior) for radius in (2, 4, 8) for prior in ((4, 2, 1), (2, 1, 1), (1, 1, 1))]
    scores = {choice: [] for choice in choices}
    for _, labels, tracks, confidence in inputs(args):
        for choice in choices:
            xy, visibility = consensus(tracks, confidence, *choice)
            scores[choice].append(metrics(labels, xy, visibility, VIS))
    grid = [
        {"settings": {"radius": radius, "prior": list(prior)}, "pilot_aj": summarize(rows)["mean"]["aj"]}
        for (radius, prior), rows in scores.items()
    ]
    best = max(grid, key=lambda result: result["pilot_aj"])
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(json.dumps({**best, "grid": grid}, indent=2) + "\n")
    print(f"Pilot consensus: {best}")


def score(args):
    settings = json.loads(args.config.read_text())["settings"]
    rows = {method: [] for method in (*THREE_MODELS, "trajectory_consensus")}
    for name, labels, tracks, confidence in inputs(args):
        for i, method in enumerate(THREE_MODELS):
            rows[method].append({"clip": name, **metrics(labels, tracks[i], confidence[i], VIS)})
        xy, visibility = consensus(tracks, confidence, **settings)
        rows["trajectory_consensus"].append({"clip": name, **metrics(labels, xy, visibility, VIS)})
    write_report(args.out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("calibrate")
    evaluate = commands.add_parser("score")
    for command, run in ((fit, calibrate), (evaluate, score)):
        command.set_defaults(run=run)
        for key in ("cache", "clips", "config"):
            command.add_argument(f"--{key}", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
