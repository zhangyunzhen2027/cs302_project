"""Check DINOv2 re-tracking proposals against SAM 2.1 video masks."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from cs302_consensus import metrics, write_report
from cs302_recovery import PIXEL_SCALE, recover_positions
from cs302_robotrack import SIZE, VIS, records, store_npz
from robotrack import bench
from robotrack.metrics import THRESHOLDS


def load_npz(path):
    with np.load(path) as file:
        return dict(file)


def base_and_recovery(clip, recovered):
    tracks, confidence, _ = recover_positions(clip, recovered, "dino", 12, 0.15)
    original_visible = clip["vis"] >= VIS
    proposed = (confidence >= VIS) & ~original_visible
    return tracks, original_visible, proposed


def load_sam(repo, checkpoint):
    sys.path.insert(0, str(repo.resolve()))
    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml",
                                      str(checkpoint), device="cuda", apply_postprocessing=False)


def lookup_logits(mask, xy):
    scale = mask.new_tensor([mask.shape[-1] - 1, mask.shape[-2] - 1])
    locations = torch.as_tensor(xy, device=mask.device, dtype=mask.dtype)
    xy_normalized = (2 * locations / scale - 1)[:, None]
    logits = F.grid_sample(mask, xy_normalized, align_corners=True).squeeze(1).squeeze(1)
    inside_image = ((locations >= 0) & (locations <= scale)).all(-1)
    return logits.masked_fill(~inside_image, -20)


@torch.inference_mode()
def predict_masks(predictor, frames, clip, tracks, proposed, stride):
    shape = proposed.shape
    logits = np.full((*shape, 2), np.nan, dtype=np.float32)
    area = np.full(shape, np.nan, dtype=np.float32)
    presence = area.copy()
    points = np.flatnonzero(proposed.any(0))
    if not len(points):
        return {"logits": logits, "area": area, "presence": presence}
    query_frames = clip["query_frames"][points]
    checked = proposed[:, points].copy()
    # Inspect low-margin baseline predictions for the same points as a
    # separate experiment. Only evaluate frames within the recovery span.
    for i, point in enumerate(points):
        candidate_frames = np.flatnonzero(proposed[:, point])
        start, end = max(query_frames[i] + 1, candidate_frames[0] - 20), candidate_frames[-1] + 1
        confidence = clip["vis"][start:end, point]
        checked[start:end, i] |= (confidence >= VIS) & (confidence <= 0.85)
    frames_needed = np.flatnonzero(checked.any(1))
    sampled_frames = np.unique(np.r_[query_frames, frames_needed,
                                    np.arange(query_frames.min(), frames_needed.max() + 1, stride)])
    with TemporaryDirectory(prefix="cs302-sam-recovery-") as tmp:
        for frame, source in enumerate(sampled_frames):
            target = Path(tmp) / f"{frame:06}.jpg"
            if not cv2.imwrite(str(target), cv2.cvtColor(frames[source], cv2.COLOR_RGB2BGR)):
                raise OSError(f"failed to write {target}")
        state = predictor.init_state(tmp, offload_video_to_cpu=True, async_loading_frames=True)
        for point, source in zip(points, query_frames):
            predictor.add_new_points_or_box(
                state, frame_idx=int(np.searchsorted(sampled_frames, source)), obj_id=int(point),
                points=clip["gt"][source, point][None].copy(), labels=np.ones(1, dtype=np.int32),
            )
        for frame, objects, mask in predictor.propagate_in_video(state):
            t = int(sampled_frames[frame])
            chosen = np.flatnonzero(checked[t])
            if not len(chosen):
                continue
            ids = np.asarray(objects)[chosen]
            xy = np.stack((clip["base"][t, ids], tracks[t, ids]), axis=1)
            mask = mask[chosen].float()
            logits[t, ids] = lookup_logits(mask, xy).cpu().numpy()
            area[t, ids] = (mask[:, 0, ::4, ::4] > 0).float().mean(dim=(1, 2)).cpu().numpy()
            obj_logits = []
            for i in chosen:
                output = state["output_dict_per_obj"][int(i)]
                frame_output = output["cond_frame_outputs"].get(frame)
                if frame_output is None:
                    frame_output = output["non_cond_frame_outputs"][frame]
                obj_logits.append(frame_output["object_score_logits"].reshape(()))
            presence[t, ids] = torch.stack(obj_logits).float().cpu().numpy()
        predictor.reset_state(state)
    return {"logits": logits, "area": area, "presence": presence}


def prepare(args):
    model = load_sam(args.repo, args.checkpoint)
    cv2.setNumThreads(2)
    for name, clip in records(args.input, args.clips):
        output = args.mask_cache / f"{name}.npz"
        if output.exists():
            continue
        recovered = load_npz(args.recovery / f"{name}.npz")
        tracks, _, proposed = base_and_recovery(clip, recovered)
        video = bench.load_clip(args.data_root / name, SIZE) if proposed.any() else None
        if video is not None and len(video.frames) != len(tracks):
            raise ValueError(f"video and recovery predictions differ for {name}")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            masks = predict_masks(model, video.frames if video is not None else None, clip, tracks, proposed, args.stride)
        if not np.isfinite(masks["logits"][..., 1][proposed]).all():
            raise ValueError(f"failed to check all recovery point-frames for {name}")
        store_npz(output, **masks)
        print(f"{name}: {proposed.sum()} proposed visible point-frames across {proposed.any(0).sum()} points", flush=True)


def run_support(support, min_run):
    if min_run > 1:
        forward = np.zeros_like(support, dtype=np.int32)
        backward = np.zeros_like(forward)
        for t in range(len(support)):
            forward[t] = support[t] * (1 + (forward[t - 1] if t else 0))
        for t in reversed(range(len(support))):
            backward[t] = support[t] * (1 + (backward[t + 1] if t + 1 < len(support) else 0))
        support &= forward + backward - 1 >= min_run
    return support


def reliable_object(masks):
    return (masks["area"] >= 0.0002) & (masks["area"] <= 0.65) & (masks["presence"] >= 0)


def mask_support(masks, threshold, min_run):
    support = (masks["logits"][..., 1] >= threshold) & reliable_object(masks)
    return run_support(support, min_run)


def mask_veto(masks, threshold, min_run):
    contrary = (masks["logits"][..., 1] < threshold) & reliable_object(masks)
    return run_support(contrary, min_run)


def clip_metrics(clip, tracks, visible):
    return metrics({**clip, "gt": clip["gt"] * PIXEL_SCALE}, tracks * PIXEL_SCALE, visible, VIS)


def count_recovery(clip, tracks, proposed, accepted):
    after_query = np.arange(len(proposed))[:, None] > clip["query_frames"]
    hidden = ~clip["visible"] & after_query
    error = np.linalg.norm((tracks - clip["gt"]) * PIXEL_SCALE, axis=-1)
    return {"proposed": int((proposed & after_query).sum()),
            "false_proposed": int((proposed & hidden).sum()),
            "accepted": int((accepted & after_query).sum()),
            "false_accepted": int((accepted & hidden).sum()),
            "accepted_within_4px": int((accepted & after_query & clip["visible"] & (error < 4)).sum())}


def optimistic_bound(clip, tracks, base, proposed):
    """Upper bound with per-threshold recovery and coordinate choices from GT."""
    after_query = np.arange(len(base))[:, None] > clip["query_frames"]
    known_visible = base & after_query
    truth = clip["visible"] & after_query
    distance = np.linalg.norm((tracks - clip["gt"]) * PIXEL_SCALE, axis=-1)
    old_distance = np.linalg.norm((clip["base"] - clip["gt"]) * PIXEL_SCALE, axis=-1)
    best = np.minimum(distance, old_distance)
    bounds = []
    for threshold in THRESHOLDS:
        old_true = known_visible & truth & (best < threshold)
        new_true = proposed & truth & (distance < threshold)
        old_false = known_visible & ~old_true
        bounds.append((old_true | new_true).sum() / (truth.sum() + old_false.sum()))
    return float(np.mean(bounds))


def load_records(args):
    for name, clip in records(args.input, args.clips):
        recovered = load_npz(args.recovery / f"{name}.npz")
        masks = load_npz(args.mask_cache / f"{name}.npz")
        tracks, base, proposed = base_and_recovery(clip, recovered)
        yield name, clip, tracks, base, proposed, masks


def calibrate(args):
    modes = {"confirmation": ((0, 1, 2, 4), mask_support),
             "veto": ((0, -1, -2, -4), mask_veto)}
    scores = {name: {(threshold, frames): [] for threshold in thresholds for frames in (1, 3, 5)}
              for name, (thresholds, _) in modes.items()}
    for _, clip, tracks, base, proposed, masks in load_records(args):
        for name, (_, rule) in modes.items():
            for setting, values in scores[name].items():
                decision = rule(masks, *setting)
                accepted = proposed & (~decision if name == "veto" else decision)
                values.append(clip_metrics(clip, tracks, base | accepted)["aj"])
    result = {}
    for mode, settings in scores.items():
        grid = [{"threshold": k[0], "min_run": k[1], "aj": 100 * float(np.mean(v))}
                for k, v in settings.items()]
        result[mode] = {**max(grid, key=lambda row: row["aj"]), "grid": grid}
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(json.dumps(result, indent=2) + "\n")
    for mode, config in result.items():
        print(mode, config["threshold"], config["min_run"], config["aj"])


def score(args):
    config = (json.loads(args.config.read_text()) if args.config else
              {"confirmation": {"threshold": 0, "min_run": 3}, "veto": {"threshold": -2, "min_run": 3}})
    confirmation, restriction = config["confirmation"], config["veto"]
    rows = {key: [] for key in ("cotracker3", "dino_recovery", "sam_recovery",
                               "sam_recovery_veto_only", "sam_recovery_and_baseline_veto",
                               "oracle_recovery_visibility")}
    for name, clip, tracks, base, proposed, masks in load_records(args):
        accepted = proposed & mask_support(masks, confirmation["threshold"], confirmation["min_run"])
        candidate_veto = mask_veto(masks, restriction["threshold"], restriction["min_run"])
        # A strongly negative mask can also veto uncertain baseline detections
        # near a recovery. Missing or unreliable masks leave the baseline alone.
        object_reliable = reliable_object(masks)
        veto = base & (clip["vis"] <= 0.85) & object_reliable & (masks["logits"].max(-1) < -2)
        methods = {
            "cotracker3": (clip["base"], base, np.zeros_like(base)),
            "dino_recovery": (tracks, base | proposed, proposed),
            "sam_recovery": (tracks, base | accepted, accepted),
            "sam_recovery_veto_only": (tracks, base | (proposed & ~candidate_veto), proposed & ~candidate_veto),
            "sam_recovery_and_baseline_veto": (tracks, (base & ~veto) | accepted, accepted),
            "oracle_recovery_visibility": (tracks, base | (proposed & clip["visible"]), proposed & clip["visible"]),
        }
        for method, (positions, visible, additions) in methods.items():
            row = clip_metrics(clip, positions, visible)
            counts = count_recovery(clip, positions, proposed, additions)
            if method == "oracle_recovery_visibility":
                row["optimistic_upper_bound_aj"] = optimistic_bound(clip, tracks, base, proposed)
            if method == "sam_recovery_and_baseline_veto":
                counts["vetoed"] = int(veto.sum())
                counts["true_vetoed"] = int((veto & ~clip["visible"]).sum())
            rows[method].append({"clip": name, **row, **counts})
    write_report(args.out, rows)
    for method, result in rows.items():
        if method != "cotracker3":
            print(method, {key: sum(row[key] for row in result)
                           for key in ("proposed", "false_proposed", "accepted", "false_accepted",
                                       "accepted_within_4px")})
    bound = np.mean([row["optimistic_upper_bound_aj"] for row in rows["oracle_recovery_visibility"]])
    print(f"Optimistic AJ ceiling for checking the existing recovery proposals: {100 * bound:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("prepare", prepare), ("calibrate", calibrate), ("score", score)):
        sub = commands.add_parser(name)
        sub.set_defaults(fn=fn)
        for arg in ("input", "recovery", "clips", "mask-cache"):
            sub.add_argument(f"--{arg}", required=True, type=Path)
        if name == "prepare":
            for arg in ("repo", "checkpoint", "data-root"):
                sub.add_argument(f"--{arg}", required=True, type=Path)
            sub.add_argument("--stride", type=int, default=3)
        else:
            sub.add_argument("--config", type=Path, required=name == "calibrate")
            if name == "score":
                sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare" and args.stride < 1:
        parser.error("--stride must be positive")
    args.fn(args)


if __name__ == "__main__":
    main()
