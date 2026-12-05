"""Verify SAM and DINOv2 recovery using agreement after reappearance."""

import argparse
from dataclasses import asdict, dataclass, replace
from itertools import product
import json
from pathlib import Path

import numpy as np

from cs302_consensus import write_report
from cs302_multi_recovery import recovery_cache
from cs302_recovery import PIXEL_SCALE
from cs302_sam_recovery import clip_metrics
from cs302_selective_recovery import (
    CALIBRATED_VISIBILITY,
    Settings as SelectiveSettings,
    cached_clips,
    recovery_evidence,
    selective_recovery,
)


@dataclass(frozen=True)
class Settings:
    max_cycle_cost: int
    required_confirmations: int
    future_frames: int


def following_count(matches, window):
    """Count confirmations strictly after each frame within a fixed horizon."""
    prefix = np.pad(matches.cumsum(axis=0), ((1, 0), (0, 0)))
    start = np.arange(1, len(matches) + 1)
    end = np.minimum(start + window, len(matches))
    return prefix[end] - prefix[start]


def prepare_evidence(clip, candidates, masks):
    evidence = recovery_evidence(clip, recovery_cache(candidates, "sam_fill"), masks)
    if evidence is None:
        return None
    evidence["anchor_agreement"] = (
        (clip["vis"][:, evidence["points"]] >= 0.85)
        & (evidence["confidence"] >= CALIBRATED_VISIBILITY)
        & (evidence["distance"] <= 2)
        & (evidence["affinity"] >= 0.50)
    )
    return evidence


def verified_recovery(clip, evidence, settings, *, baseline_threshold=CALIBRATED_VISIBILITY):
    tracks = clip["base"].copy()
    baseline_visible = clip["vis"] >= baseline_threshold
    visible = baseline_visible.copy()
    if evidence is None:
        return tracks, visible
    confidence = evidence["confidence"]
    cost = evidence["cycle"]
    confirmations = following_count(evidence["anchor_agreement"], settings.future_frames)
    appearance_matches = ((evidence["distance"] <= 2)
                          | ((evidence["affinity"] >= 0.65) & (evidence["gain"] >= 0.10)))
    accepted = (evidence["eligible"]
                & (confidence >= CALIBRATED_VISIBILITY)
                & (cost <= settings.max_cycle_cost)
                & appearance_matches
                & (confirmations >= settings.required_confirmations))
    quality = confidence + 0.5 * evidence["gain"] - 0.02 * cost
    best = np.full(visible.shape, -np.inf, dtype=np.float32)
    for event, point in enumerate(evidence["points"]):
        use = (accepted[:, event] & ~baseline_visible[:, point]
               & (quality[:, event] > best[:, point]))
        tracks[use, point] = evidence["tracks"][use, event]
        visible[use, point] = True
        best[use, point] = quality[use, event]
    return tracks, visible


def calibrate(args):
    choices = [Settings(*values) for values in product((3, 5, 8), (2, 4), (8, 16, 32))]
    values = {choice: [] for choice in choices}
    for _, clip, proposals, masks in cached_clips(args):
        evidence = prepare_evidence(clip, proposals, masks)
        for choice in choices:
            xy, visible = verified_recovery(clip, evidence, choice)
            values[choice].append(clip_metrics(clip, xy, visible)["aj"])
    grid = [{"settings": asdict(choice), "pilot_aj": 100 * float(np.mean(aj))}
            for choice, aj in values.items()]
    best = max(grid, key=lambda row: row["pilot_aj"])
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(json.dumps({**best, "grid": grid}, indent=2) + "\n")
    print(f"Pilot calibration: {best}")


def score(args):
    settings = Settings(**json.loads(args.config.read_text())["settings"])
    previous = SelectiveSettings(**json.loads(args.selective_config.read_text())["settings"])
    rows = {mode: [] for mode in ("cotracker3_threshold_075", "sam_dino_selective",
                                  "without_later_confirmation", "sam_dino_verified")}
    for name, clip, proposals, masks in cached_clips(args):
        first_evidence = recovery_evidence(clip, recovery_cache(proposals, previous.source), masks)
        evidence = prepare_evidence(clip, proposals, masks)
        baseline = clip["vis"] >= CALIBRATED_VISIBILITY
        methods = {
            "cotracker3_threshold_075": (clip["base"], baseline),
            "sam_dino_selective": selective_recovery(clip, first_evidence, previous),
            "without_later_confirmation": verified_recovery(clip, evidence, replace(settings, required_confirmations=0)),
            "sam_dino_verified": verified_recovery(clip, evidence, settings),
        }
        after_query = np.arange(len(baseline))[:, None] > clip["query_frames"]
        for method, (xy, visible) in methods.items():
            new = visible & ~baseline & after_query
            hidden = new & ~clip["visible"]
            error = np.linalg.norm((xy - clip["gt"]) * PIXEL_SCALE, axis=-1)
            rows[method].append({
                "clip": name, **clip_metrics(clip, xy, visible),
                "added_visible": int(new.sum()),
                "false_added": int(hidden.sum()),
                "added_true_within_4px": int((new & clip["visible"] & (error < 4)).sum()),
            })
    write_report(args.out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("calibrate", calibrate), ("score", score)):
        sub = commands.add_parser(name)
        sub.set_defaults(fn=fn)
        for key in ("input", "clips", "candidates", "masks", "config"):
            sub.add_argument(f"--{key}", required=True, type=Path)
        if name == "score":
            sub.add_argument("--selective-config", required=True, type=Path)
            sub.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
