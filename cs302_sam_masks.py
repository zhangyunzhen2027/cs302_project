"""Test SAM 2.1 point-prompted masks as a spatial prior for track fusion."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from cs302_consensus import consensus, default_prior, metrics, prediction_models, write_report
from cs302_robotrack import SIZE, read_names, store_npz
from robotrack import bench


def inside_mask(mask, xy):
    height, width = mask.shape
    px = (xy * np.array([width - 1, height - 1]) / 255).round().astype(np.int64)
    x, y = px[..., 0], px[..., 1]
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    return mask[y.clip(0, height - 1), x.clip(0, width - 1)] & valid


@torch.inference_mode()
def mask_support(predictor, frames, query_frames, query_xy, tracks):
    """Return tested mask membership for each tracker, frame and query."""
    _, n_frames, n_points = tracks.shape[:3]
    support = np.ones(tracks.shape[:-1], dtype=np.float32)
    useful = np.zeros((n_frames, n_points), dtype=bool)
    with TemporaryDirectory(prefix="cs302-sam-") as tmp:
        for frame, rgb in enumerate(frames):
            filename = Path(tmp) / f"{frame:06}.jpg"
            if not cv2.imwrite(str(filename), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(f"failed to write {filename}")
        init = predictor.init_state(tmp, offload_video_to_cpu=True, async_loading_frames=True)
        to_pixels = np.array([frames.shape[2] - 1, frames.shape[1] - 1], np.float32) / 255
        for point, query in enumerate(query_frames):
            predictor.add_new_points_or_box(
                init, frame_idx=int(query), obj_id=point,
                points=(query_xy[point] * to_pixels)[None], labels=np.ones(1, dtype=np.int32),
            )
        for frame, points, logits in predictor.propagate_in_video(init):
            if frame >= n_frames:
                break
            masks = (logits[:, 0] > 0).cpu().numpy()
            for point, mask in zip(points, masks):
                if frame <= query_frames[point] or not 0.0002 <= mask.mean() <= 0.65:
                    continue
                inside = inside_mask(mask, tracks[:, frame, point])
                if inside.any() and not inside.all():
                    useful[frame, point] = True
                    support[:, frame, point] = inside
        predictor.reset_state(init)
    return support, useful


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--mask-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--outside-weight", type=float, default=0.35)
    args = parser.parse_args()
    if not 0 < args.outside_weight <= 1:
        parser.error("--outside-weight must be in (0, 1]")
    sys.path.insert(0, str(args.repo.resolve()))
    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml", str(args.checkpoint), device="cuda",
        apply_postprocessing=False,
    )
    names = sorted(read_names(args.clips))
    rows = {key: [] for key in ("consensus", "consensus_sam")}
    for i, name in enumerate(names, 1):
        with np.load(args.cache / f"{name}.npz") as item:
            clip = dict(item)
        tracks, confidence = clip["tracks"], clip["confidence"]
        output = args.mask_cache / f"{name}.npz"
        if not output.exists():
            video = bench.load_clip(args.data_root / name, SIZE)
            query = clip["query_frames"]
            query_xy = clip["gt"][query, np.arange(len(query))]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                inside, useful = mask_support(predictor, video.frames, query, query_xy, tracks)
            store_npz(output, inside=inside, useful=useful)
        with np.load(output) as mask:
            gate = np.where(mask["inside"], 1.0, args.outside_weight).astype(np.float32)
            n_decisions = int(mask["useful"].sum())
        prior = default_prior(prediction_models(clip))
        base = consensus(tracks, confidence, 4, prior)
        corrected = consensus(tracks, confidence, 4, prior, gate)
        for k, (p, v) in zip(rows, (base, corrected)):
            rows[k].append({"clip": name, **metrics(clip, p, v, 0.6)})
        print(f"[{i}/{len(names)}] {name}: mask distinguishes candidates on {n_decisions} point-frames", flush=True)
    write_report(args.out, rows)


if __name__ == "__main__":
    main()
