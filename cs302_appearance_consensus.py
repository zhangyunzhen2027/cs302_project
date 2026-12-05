"""Measure DINOv2 appearance and SAM region support along consensus tracks."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cs302_consensus import consensus, metrics, summarize, write_report
from cs302_multi_recovery import DINO_SIZE, PATCH_GRID
from cs302_rematch import DinoMatcher, sample_grid
from cs302_robotrack import SIZE, VIS, bench, store_npz
from cs302_trajectory_consensus import inputs


@torch.inference_mode()
def appearance(matcher, frames, tracks, query_frames, query_xy):
    grid = matcher.feature_grid(frames, intermediate=True)
    device = grid.device
    frames_count, channels, height, width = grid.shape
    models, _, points = tracks.shape[:3]

    def to_grid(position):
        position = torch.as_tensor(position, device=device, dtype=torch.float32)
        frame_size = position.new_tensor(SIZE[::-1])
        grid_size = position.new_tensor((width, height))
        return ((position / 255 * (frame_size - 1) + 0.5) * grid_size / frame_size) - 0.5

    query_features = grid.new_empty((points, channels))
    query_positions = to_grid(query_xy)
    for frame in np.unique(query_frames):
        point_ids = torch.as_tensor(np.flatnonzero(query_frames == frame), device=device)
        query_features[point_ids] = sample_grid(grid[frame:frame + 1], query_positions[point_ids][None])[0]
    query_features = F.normalize(query_features, dim=-1)

    positions = to_grid(tracks.transpose(1, 0, 2, 3).reshape(frames_count, models * points, 2))
    candidates = sample_grid(grid, positions).reshape(frames_count, models, points, channels)
    similarity = (F.normalize(candidates, dim=-1) * query_features[None, None]).sum(dim=-1)
    similarity = similarity.permute(1, 0, 2).cpu().numpy()
    in_frame = ((tracks >= 0) & (tracks <= 255)).all(axis=-1)
    return np.where(in_frame, similarity, -1)


def sam_support(masks, tracks):
    """Return signed region support only where a nearby SAM sample is usable."""
    result = np.zeros(tracks.shape[:3], dtype=np.int8)
    nearest = np.full(tracks.shape[:3], 5, dtype=np.int8)
    width, height = PATCH_GRID[::-1]
    frame_size = np.asarray(SIZE[::-1])
    scale = np.asarray([width, height]) / frame_size
    patch = np.floor((tracks * (frame_size - 1) / 255 + 0.5) * scale).astype(np.int32)
    for (frame, point), mask in zip(masks["indices"], masks["regions"]):
        first, last = max(0, frame - 4), min(tracks.shape[1], frame + 5)
        span = np.arange(first, last)
        step = abs(span - frame)
        nearby = np.linalg.norm(tracks[:, span, point] - tracks[:, frame:frame + 1, point], axis=-1) <= 4
        update = nearby & (step < nearest[:, span, point])
        x, y = patch[:, span, point].transpose(2, 0, 1)
        in_grid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        hit = in_grid & mask[y.clip(0, height - 1), x.clip(0, width - 1)]
        result[:, span, point] = np.where(update, np.where(hit, 1, -1), result[:, span, point])
        nearest[:, span, point] = np.where(update, step, nearest[:, span, point])
    return result


def prepare(args):
    matcher = DinoMatcher(args.dino, "cuda", size=DINO_SIZE, batch_size=args.batch_size)
    for name, labels, tracks, _ in inputs(args):
        output = args.output / f"{name}.npz"
        if output.exists():
            continue
        clip = bench.load_clip(args.data_root / name, SIZE)
        queries = labels["query_frames"]
        if len(clip.frames) != tracks.shape[1] or not np.array_equal(clip.visible.argmax(0), queries):
            raise ValueError(f"{name}: video and tracker queries differ")
        query_xy = labels["gt"][queries, np.arange(len(queries))]
        similarity = appearance(matcher, clip.frames, tracks, queries, query_xy)
        with np.load(args.masks / f"{name}.npz", allow_pickle=False) as masks:
            region_support = sam_support(masks, tracks)
        store_npz(output, appearance=similarity, sam_support=region_support)
        print(f"{name}: {len(clip.frames)} frames scored", flush=True)


@dataclass(frozen=True)
class Settings:
    appearance_weight: float
    mask_weight: float
    disagreement: float
    reweight_visibility: bool


SPATIAL_ONLY = Settings(0, 0, 4, False)


def observations(args):
    for name, labels, tracks, confidence in inputs(args):
        path = args.evidence / f"{name}.npz"
        with np.load(path, allow_pickle=False) as evidence:
            cosine, region = evidence["appearance"], evidence["sam_support"]
        if cosine.shape != confidence.shape or region.shape != confidence.shape:
            raise ValueError(f"{path}: image evidence and tracker predictions have different dimensions")
        disagreement = np.linalg.norm(tracks[:, None] - tracks[None, :], axis=-1).max(axis=(0, 1))
        yield name, labels, tracks, confidence, cosine, region, disagreement


def reweight(tracks, confidence, cosine, region, disagreement, spatial, settings):
    relative_appearance = cosine - cosine.mean(axis=0)
    log_weight = settings.appearance_weight * relative_appearance + settings.mask_weight * region
    log_weight = np.clip(log_weight, -1.0, 1.0)
    support = np.exp(log_weight * (disagreement >= settings.disagreement))
    xy, visibility = consensus(tracks, confidence, **spatial, mask_support=support)
    if settings.reweight_visibility:
        weights = np.asarray(spatial["prior"], dtype=np.float32)[:, None, None] * support
        visibility = (weights * confidence).sum(axis=0) / weights.sum(axis=0)
    return xy, visibility


def calibrate(args):
    spatial = json.loads(args.spatial_config.read_text())["settings"]
    choices = [SPATIAL_ONLY] + [
        Settings(*values) for values in product((0, 1, 2, 4, 8), (0, .15, .35, .6), (2, 4, 8), (False, True))
        if values[0] or values[1]
    ]
    scores = {choice: [] for choice in choices}
    for _, labels, tracks, confidence, cosine, region, disagreement in observations(args):
        for choice in choices:
            xy, visibility = reweight(tracks, confidence, cosine, region, disagreement, spatial, choice)
            scores[choice].append(metrics(labels, xy, visibility, VIS))
    pilot = {choice: summarize(rows)["mean"]["aj"] for choice, rows in scores.items()}
    ranked = sorted(choices, key=pilot.__getitem__, reverse=True)
    best = {
        "spatial_only": SPATIAL_ONLY,
        "dino_only": next(choice for choice in ranked if choice.appearance_weight and not choice.mask_weight),
        "sam_only": next(choice for choice in ranked if choice.mask_weight and not choice.appearance_weight),
        "dino_and_sam": next(choice for choice in ranked if choice.appearance_weight and choice.mask_weight),
    }
    result = {
        "settings": {method: asdict(rule) for method, rule in best.items()},
        "pilot_aj": {method: pilot[rule] for method, rule in best.items()},
        "grid": [{"settings": asdict(rule), "pilot_aj": pilot[rule]} for rule in ranked],
    }
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Pilot AJ: {result['pilot_aj']}")


def diagnostic_counts(labels, tracks, confidence, cosine, region, disagreement):
    """Check which signal finds a correct candidate in ambiguous visible frames."""
    distance = np.linalg.norm(tracks - labels["gt"][None], axis=-1)
    correct = (distance < 4) & labels["visible"][None]
    after = np.arange(len(labels["gt"]))[:, None] > labels["query_frames"]
    ambiguous = (disagreement >= 4) & after & correct.any(axis=0) & ~correct.all(axis=0)
    confident = np.take_along_axis(correct, confidence.argmax(axis=0)[None], axis=0)[0]
    similar = np.take_along_axis(correct, cosine.argmax(axis=0)[None], axis=0)[0]
    return {
        "ambiguous_visible_point_frames": int(ambiguous.sum()),
        "highest_tracker_confidence_correct": int((confident & ambiguous).sum()),
        "highest_dino_similarity_correct": int((similar & ambiguous).sum()),
        "positive_sam_evidence_available": int(((region > 0).any(axis=0) & ambiguous).sum()),
    }


def score(args):
    spatial = json.loads(args.spatial_config.read_text())["settings"]
    selected = json.loads(args.config.read_text())["settings"]
    rows = {method: [] for method in selected}
    counts = Counter()
    for name, labels, tracks, confidence, cosine, region, disagreement in observations(args):
        if args.diagnostics is not None:
            counts.update(diagnostic_counts(labels, tracks, confidence, cosine, region, disagreement))
        for method, values in selected.items():
            xy, visibility = reweight(tracks, confidence, cosine, region, disagreement, spatial, Settings(**values))
            rows[method].append({"clip": name, **metrics(labels, xy, visibility, VIS)})
    write_report(args.out, rows)
    if args.diagnostics is not None:
        args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
        args.diagnostics.write_text(json.dumps(dict(counts), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    extract = modes.add_parser("prepare")
    fit = modes.add_parser("calibrate")
    evaluate = modes.add_parser("score")
    for command, run in ((extract, prepare), (fit, calibrate), (evaluate, score)):
        command.set_defaults(run=run)
        command.add_argument("--cache", type=Path, required=True)
        command.add_argument("--clips", type=Path, required=True)
    for key in ("data-root", "dino", "masks", "output"):
        extract.add_argument(f"--{key}", type=Path, required=True)
    extract.add_argument("--batch-size", type=int, default=8)
    for command in (fit, evaluate):
        for key in ("evidence", "spatial-config", "config"):
            command.add_argument(f"--{key}", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--diagnostics", type=Path)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
