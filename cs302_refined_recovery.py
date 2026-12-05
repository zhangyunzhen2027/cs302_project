"""Evaluate verified recovery with position refinement from two CoTracker3 tracks."""

import argparse
import json
from pathlib import Path

import numpy as np

from cs302_consensus import write_report
from cs302_recovery import PIXEL_SCALE
from cs302_robotrack import SIZE, VIS, bench, make_base, records, store_npz
from cs302_sam_recovery import clip_metrics, load_npz
from cs302_selective_recovery import cached_clips
from cs302_verified_recovery import Settings, prepare_evidence, verified_recovery


# These settings were fixed on the 13 pilot clips before the comparison.
AGREEMENT_RADIUS = 4
OFFLINE_POSITION_WEIGHT = 0.40


def prepare_offline(args):
    tracker = make_base(args.cotracker_repo, "offline", "cuda")
    for name, clip in records(args.input, args.clips):
        target = args.cache / f"{name}.npz"
        if target.exists():
            continue
        source = bench.load_clip(args.data_root / name, SIZE)
        query_frames = source.visible.argmax(0)
        if not np.array_equal(source.tracks, clip["gt"]) or not np.array_equal(query_frames, clip["query_frames"]):
            raise ValueError(f"{name}: video annotations and cached query points differ")
        query_xy = source.tracks[query_frames, np.arange(len(query_frames))]
        tracks, confidence = tracker(source.frames, query_xy, query_frames)
        store_npz(target, tracks=tracks, visibility_prob=confidence)
        print(f"{name}: cached offline trajectories", flush=True)


def score(args):
    settings = Settings(**json.loads(args.config.read_text())["settings"])
    rows = {method: [] for method in (
        "cotracker3", "verified_recovery", "position_refinement", "recovery_and_position_refinement",
    )}
    for name, clip, proposals, masks in cached_clips(args):
        baseline = clip["base"]
        baseline_visible = clip["vis"] >= VIS
        recovered, recovered_visible = verified_recovery(
            clip, prepare_evidence(clip, proposals, masks), settings, baseline_threshold=VIS,
        )
        offline_path = args.offline / f"{name}.npz"
        offline = load_npz(offline_path)
        alternative, confidence = offline["tracks"], offline["visibility_prob"]
        if alternative.shape != baseline.shape or confidence.shape != baseline_visible.shape:
            raise ValueError(f"{offline_path}: offline predictions and cached query points differ")
        distance = np.linalg.norm((alternative - baseline) * PIXEL_SCALE, axis=-1)
        agree = baseline_visible & (confidence >= VIS) & (distance <= AGREEMENT_RADIUS)

        refined = baseline.copy()
        refined[agree] = (1 - OFFLINE_POSITION_WEIGHT) * baseline[agree] + OFFLINE_POSITION_WEIGHT * alternative[agree]
        combined = recovered.copy()
        combined[agree] = refined[agree]

        estimates = {
            "cotracker3": (baseline, baseline_visible),
            "verified_recovery": (recovered, recovered_visible),
            "position_refinement": (refined, baseline_visible),
            "recovery_and_position_refinement": (combined, recovered_visible),
        }
        for method, (tracks, visible) in estimates.items():
            rows[method].append({"clip": name, **clip_metrics(clip, tracks, visible)})

    write_report(args.out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-offline")
    evaluate = commands.add_parser("score")
    for command, run in ((prepare, prepare_offline), (evaluate, score)):
        command.set_defaults(run=run)
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--clips", type=Path, required=True)
    for key in ("data-root", "cotracker-repo", "cache"):
        prepare.add_argument(f"--{key}", type=Path, required=True)
    for key in ("candidates", "masks", "config", "offline", "out"):
        evaluate.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
