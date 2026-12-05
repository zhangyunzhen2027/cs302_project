"""Compute proposal and SAM coverage from the packaged numeric caches."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs302_multi_recovery import PATCH_GRID, proposal_diagnostic, recovery_events, search_frames
from cs302_robotrack import SIZE, records
from cs302_sam_recovery import load_npz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "replay")
    parser.add_argument("--clips", type=Path, default=ROOT / "data" / "splits" / "recovery-check-clips.txt")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "candidate-diagnostics.json")
    args = parser.parse_args()
    totals = {
        "events": 0, "visible_events": 0, "candidate_hits_4px": 0, "ranked_hits_4px": 0,
        "pools_changed_by_sam": 0, "seeds_changed_by_sam": 0, "sampled_point_frames": 0,
        "usable_masks": 0, "visible_points_with_usable_mask": 0, "visible_points_inside_mask": 0,
    }
    area_sum = 0.0
    grid_size = np.array(PATCH_GRID[::-1])
    for name, clip in records(args.data / "baseline", args.clips):
        events = recovery_events(clip, 32)
        candidates = load_npz(args.data / "candidates" / f"{name}.npz")
        masks = load_npz(args.data / "masks" / f"{name}.npz")
        metrics = proposal_diagnostic(clip, candidates, "sam")
        sampled = {(time, point) for point, start, end in events
                   for time in search_frames(start, end, len(clip["base"]))}
        frame_ids, points = masks["indices"].T
        visible = clip["visible"][frame_ids, points]
        patch_xy = (clip["gt"][frame_ids, points] + 0.5) * grid_size / np.array(SIZE[::-1])
        x, y = np.floor(patch_xy).astype(np.int32).clip(0, grid_size - 1).T
        inside = masks["regions"][np.arange(len(frame_ids)), y, x]
        totals["events"] += metrics["events"]
        totals["visible_events"] += sum(bool(clip["visible"][search_frames(start, end, len(clip["base"])), point].any())
                                        for point, start, end in events)
        totals["candidate_hits_4px"] += metrics["candidate_hit_4px"]
        totals["ranked_hits_4px"] += metrics["ranked_hit_4px"]
        totals["pools_changed_by_sam"] += metrics["pool_differs_from_global"]
        totals["seeds_changed_by_sam"] += metrics["seed_differs_from_global"]
        totals["sampled_point_frames"] += len(sampled)
        totals["usable_masks"] += len(frame_ids)
        totals["visible_points_with_usable_mask"] += int(visible.sum())
        totals["visible_points_inside_mask"] += int((inside & visible).sum())
        area_sum += float(masks["regions"].mean(axis=(1, 2)).sum())
    totals["mean_mask_grid_fraction"] = area_sum / max(1, totals["usable_masks"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
