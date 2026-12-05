"""Confirm DINOv2 and CoTracker3 recovery tracks with local SAM mask evidence."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np

from cs302_consensus import write_report
from cs302_multi_recovery import PATCH_GRID, recovery_cache
from cs302_recovery import PIXEL_SCALE, recover_positions
from cs302_robotrack import SIZE, VIS, records
from cs302_sam_recovery import clip_metrics, load_npz


# This threshold was selected on the earlier eight-clip simulation validation set.
CALIBRATED_VISIBILITY = 0.75


@dataclass(frozen=True)
class Settings:
    source: str
    max_cycle_error: int
    max_near_distance: int
    min_confidence: float
    allow_far: bool


def sam_agreement(masks, tracks, points):
    """Check the candidate track at SAM timestamps within four frames."""
    shape = tracks.shape[:2]
    inside = np.zeros(shape, dtype=np.int16)
    outside = np.zeros_like(inside)
    grid_size = np.array(PATCH_GRID[::-1])
    image_size = np.array(SIZE[::-1])
    xy = np.floor((tracks + 0.5) * grid_size / image_size).astype(np.int32)
    columns = {point: np.flatnonzero(points == point) for point in np.unique(points)}
    for (frame, point), mask in zip(masks["indices"], masks["regions"]):
        indices = columns.get(point)
        if indices is None:
            continue
        x, y = xy[frame, indices].T
        valid = (x >= 0) & (x < grid_size[0]) & (y >= 0) & (y < grid_size[1])
        hit = valid & mask[y.clip(0, grid_size[1] - 1), x.clip(0, grid_size[0] - 1)]
        span = slice(max(0, frame - 4), min(len(tracks), frame + 5))
        inside[span, indices] += hit
        outside[span, indices] += ~hit
    return (inside > 0) & (outside == 0)


def recovery_evidence(clip, candidate, masks):
    if not candidate:
        return None
    events = candidate["events"]
    points = events[:, 0]
    tracks = candidate["dino_tracks"]
    base_tracks = clip["base"][:, points]
    t = np.arange(len(tracks))[:, None]
    earliest = np.maximum(events[:, 1], candidate["dino_t"])
    in_segment = (t >= earliest) & (t < events[:, 2] + 60)
    return {
        "points": points,
        "tracks": tracks,
        "eligible": in_segment & sam_agreement(masks, tracks, points),
        "confidence": candidate["dino_vis"],
        "cycle": candidate["dino_cycle"],
        "distance": np.linalg.norm((tracks - base_tracks) * PIXEL_SCALE, axis=-1),
        "affinity": candidate["dino_appearance"],
        "gain": candidate["dino_appearance"] - candidate["dino_base_appearance"],
    }


def selective_recovery(clip, evidence, settings):
    base = clip["base"]
    tracks = base.copy()
    originally_visible = clip["vis"] >= CALIBRATED_VISIBILITY
    visible = originally_visible.copy()
    if evidence is None:
        return tracks, visible

    confidence = evidence["confidence"]
    cycle = evidence["cycle"]
    accepted = (evidence["eligible"] & (cycle <= settings.max_cycle_error)
                & (confidence >= settings.min_confidence))
    near = accepted & (evidence["distance"] <= settings.max_near_distance)
    far = accepted & (confidence >= 0.85) & (evidence["affinity"] >= 0.65) & (evidence["gain"] >= 0.10)
    quality = np.full(visible.shape, -np.inf, dtype=np.float32)
    for event, point in enumerate(evidence["points"]):
        alternative = evidence["tracks"][:, event]
        base_visible = originally_visible[:, point]
        spatial_score = confidence[:, event] - 0.02 * cycle[event]
        adjust = near[:, event] & base_visible & (spatial_score > quality[:, point])
        tracks[adjust, point] = 0.65 * base[adjust, point] + 0.35 * alternative[adjust]
        quality[adjust, point] = spatial_score[adjust]

        recover = near[:, event] & (clip["vis"][:, point] > 0.32)
        if settings.allow_far:
            recover |= far[:, event]
        recovery_score = spatial_score + 0.5 * evidence["gain"][:, event]
        recover &= ~base_visible & (recovery_score > quality[:, point])
        tracks[recover, point] = alternative[recover]
        visible[recover, point] = True
        quality[recover, point] = recovery_score[recover]
    return tracks, visible


def cached_clips(args):
    for name, clip in records(args.input, args.clips):
        candidates = load_npz(args.candidates / f"{name}.npz")
        masks = load_npz(args.masks / f"{name}.npz")
        yield name, clip, candidates, masks


def calibrate(args):
    settings = [Settings(*values) for values in
                product(("sam", "sam_fill"), (3, 5, 8), (2, 4), (0.75, 0.85), (False, True))]
    results = {choice: [] for choice in settings}
    for _, clip, proposals, masks in cached_clips(args):
        evidence = {source: recovery_evidence(clip, recovery_cache(proposals, source), masks)
                    for source in ("sam", "sam_fill")}
        for choice in settings:
            xy, visible = selective_recovery(clip, evidence[choice.source], choice)
            results[choice].append(clip_metrics(clip, xy, visible)["aj"])
    grid = [{"settings": asdict(choice), "aj": 100 * float(np.mean(values))}
            for choice, values in results.items()]
    best = max(grid, key=lambda result: result["aj"])
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(json.dumps({**best, "grid": grid}, indent=2) + "\n")
    print(f"Pilot: {best}")


def score(args):
    settings = Settings(**json.loads(args.config.read_text())["settings"])
    rows = {mode: [] for mode in (
        "cotracker3", "cotracker3_threshold_075", "previous_sam_recovery",
        "previous_sam_recovery_threshold_075", "sam_dino_selective",
    )}
    for name, clip, proposals, masks in cached_clips(args):
        evidence = recovery_evidence(clip, recovery_cache(proposals, settings.source), masks)
        selective_xy, selective_vis = selective_recovery(clip, evidence, settings)
        previous_xy, previous_vis, _ = recover_positions(clip, recovery_cache(proposals, "sam"), "dino", 5, 0.60)
        base = clip["base"]
        base_vis = clip["vis"] >= VIS
        calibrated = clip["vis"] >= CALIBRATED_VISIBILITY
        recovered = (previous_vis >= VIS) & ~base_vis
        methods = {
            "cotracker3": (base, base_vis),
            "cotracker3_threshold_075": (base, calibrated),
            "previous_sam_recovery": (previous_xy, previous_vis >= VIS),
            "previous_sam_recovery_threshold_075": (previous_xy, calibrated | recovered),
            "sam_dino_selective": (selective_xy, selective_vis),
        }
        for method, (xy, visibility) in methods.items():
            after_query = np.arange(len(visibility))[:, None] > clip["query_frames"]
            newly_visible = visibility & ~calibrated & after_query
            rows[method].append({
                "clip": name, **clip_metrics(clip, xy, visibility),
                "added_visible_vs_threshold": int(newly_visible.sum()),
                "false_added_vs_threshold": int((newly_visible & ~clip["visible"]).sum()),
                "coordinate_changes": int((((xy - base) ** 2).sum(-1) > 1e-6).sum()),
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
            sub.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
