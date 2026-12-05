"""Fuse RoboTrack predictions in TAP-Vid coordinates and score them per clip."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from cs302_robotrack import SIZE, records, store_npz
from robotrack import bench
from robotrack.metrics import THRESHOLDS, tapvid_metrics

MODELS = (
    "robotracker-warp", "cowtracker", "robotracker", "alltracker",
    "cotracker3_online", "cotracker3_offline",
)
NORM_SIZE = (256, 256)
PRIOR = np.array([4, 2, 1, 1, 1, 0.5], dtype=np.float32)
THREE_MODELS = ("robotracker-warp", "robotracker", "cotracker3_online")


def prepare(args):
    names = MODELS if args.preset == "full" else THREE_MODELS
    if args.queries:
        inputs = records(args.queries, None)
    else:
        folders = bench.list_clips(args.data_root, skip_missing_egoexo4d=args.skip_missing_egoexo4d)
        inputs = ((folder.name, None) for folder in folders)
    for name, clip in inputs:
        out = args.cache / f"{name}.npz"
        if out.exists():
            with np.load(out) as previous:
                if prediction_models(previous) != names:
                    raise ValueError(f"{out} uses a different preset. Use another cache directory.")
            continue
        if clip is None:
            labels = bench.load_clip(args.data_root / name, SIZE)
            clip = {"gt": labels.tracks, "visible": labels.visible, "query_frames": labels.visible.argmax(0)}
            height, width = labels.source_size
        else:
            video = cv2.VideoCapture(str(args.data_root / name / "video.mp4"))
            try:
                width = video.get(cv2.CAP_PROP_FRAME_WIDTH)
                height = video.get(cv2.CAP_PROP_FRAME_HEIGHT)
            finally:
                video.release()
        if min(width, height) <= 1:
            raise ValueError(f"invalid source resolution for {name}")
        to_metric = 255 / (np.array([width, height], np.float32) - 1)
        tracks, confidence = [], []
        for model in names:
            with np.load(args.predictions / f"pred_{model}" / out.name) as pred:
                tracks.append(pred["tracks"] * to_metric)
                confidence.append(pred["visibility_prob"])
        gt = clip["gt"] * (255 / (np.array(SIZE[::-1], np.float32) - 1))
        if any(x.shape != gt.shape for x in tracks) or any(x.shape != gt.shape[:2] for x in confidence):
            raise ValueError(f"predictions use different point queries for {name}")
        store_npz(out, tracks=np.stack(tracks), confidence=np.stack(confidence), gt=gt,
                  visible=clip["visible"], query_frames=clip["query_frames"], models=np.array(names))


def clips(cache):
    for path in sorted(cache.glob("*.npz")):
        with np.load(path) as data:
            yield path.stem, dict(data)


def prediction_models(clip):
    return tuple(clip["models"]) if "models" in clip else MODELS


def default_prior(models):
    if models == THREE_MODELS:
        return np.array([4, 2, 1], dtype=np.float32)
    return PRIOR


def consensus(tracks, conf, radius, prior=PRIOR, mask_support=None):
    """Pick a supported track and average nearby predictions at its location."""
    priors = np.asarray(prior, dtype=tracks.dtype)[:, None, None]
    credibility = (0.05 + conf) * priors
    if mask_support is not None:
        credibility = credibility * mask_support
    distance = np.linalg.norm(tracks[:, None] - tracks[None, :], axis=-1)
    support = np.exp(-0.5 * (distance / radius) ** 2)
    candidate = np.sum(support * credibility[None], axis=1) * (0.5 + 0.5 * conf)
    candidate = np.where(priors > 0, candidate, -np.inf)
    best = candidate.argmax(axis=0)
    neighbors = np.take_along_axis(support, best[None, None], axis=0)[0]
    weight = credibility * neighbors
    pos = (weight[..., None] * tracks).sum(0) / weight.sum(0)[..., None]
    visibility = (priors * conf).sum(0) / priors.sum(0)
    return pos, visibility


def metrics(clip, tracks, confidence, threshold):
    query, visible, gt = (clip[k] for k in ("query_frames", "visible", "gt"))
    result = tapvid_metrics(query, ~visible.T, gt.transpose(1, 0, 2),
                            (confidence < threshold).T, tracks.transpose(1, 0, 2), NORM_SIZE)
    after = np.arange(len(visible))[:, None] > query
    was_hidden = np.vstack((np.zeros_like(visible[:1]), (~visible & after)[:-1]))
    reappeared = visible & was_hidden
    dist = np.linalg.norm((tracks - gt)[reappeared], axis=-1)
    result["reappearances"] = len(dist)
    result["reappearance_hits"] = sum(int((dist < thr).sum()) for thr in THRESHOLDS)
    return result


def summarize(rows):
    mean = {key: 100 * float(np.mean([row[key] for row in rows])) for key in ("aj", "d_avg", "oa")}
    count = sum(row["reappearances"] for row in rows)
    mean["reappearance_d_avg"] = (
        100 * sum(row["reappearance_hits"] for row in rows) / (len(THRESHOLDS) * count) if count else None
    )
    return {"mean": mean, "n_clips": len(rows), "n_reappearances": count, "clips": rows}


def score(args):
    rows = {name: [] for name in (*MODELS, "consensus")}
    variants = {}
    if args.ablate:
        variants = {
            "consensus_uniform": np.ones_like(PRIOR),
            "consensus_warp_cow": [4, 2, 0, 0, 0, 0],
            "consensus_three_families": [4, 0, 2, 0, 1, 0],
            "consensus_without_cotracker": [4, 2, 1, 1, 0, 0],
        }
        rows.update((variant, []) for variant in variants)
    for name, clip in clips(args.cache):
        models = prediction_models(clip)
        if args.ablate and models != MODELS:
            raise ValueError("--ablate requires the full preset")
        tracks, confidence = clip["tracks"], clip["confidence"]
        estimates = {"consensus": (*consensus(tracks, confidence, args.radius, default_prior(models)), args.threshold)}
        estimates.update((model, (tracks[i], confidence[i], 0.6)) for i, model in enumerate(models))
        estimates.update((variant, (*consensus(tracks, confidence, args.radius, prior), args.threshold))
                         for variant, prior in variants.items())
        for method, (pos, conf, threshold) in estimates.items():
            rows[method].append({"clip": name, **metrics(clip, pos, conf, threshold)})
    if not rows["consensus"]:
        raise ValueError(f"no predictions at {args.cache}")
    write_report(args.out, rows)


def write_report(path, rows):
    result = {method: summarize(values) for method, values in rows.items() if values}
    for method, report in result.items():
        print(f"{method:24} {report['n_clips']:3} clips  " +
              "  ".join(f"{k}={v:.3f}" for k, v in report["mean"].items() if v is not None))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    create = command.add_parser("prepare")
    create.add_argument("--queries", type=Path, help="Reuse labels from a previous cs302_robotrack run")
    create.add_argument("--predictions", type=Path, required=True)
    create.add_argument("--data-root", type=Path, required=True)
    create.add_argument("--cache", type=Path, required=True)
    create.add_argument("--preset", choices=("full", "three"), default="full")
    create.add_argument("--skip-missing-egoexo4d", action="store_true")
    create.set_defaults(fn=prepare)
    evaluate = command.add_parser("score")
    evaluate.add_argument("--cache", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--radius", type=float, default=4)
    evaluate.add_argument("--threshold", type=float, default=0.6)
    evaluate.add_argument("--ablate", action="store_true")
    evaluate.set_defaults(fn=score)
    args = parser.parse_args()
    if args.command == "score" and args.radius <= 0:
        parser.error("--radius must be positive")
    args.fn(args)


if __name__ == "__main__":
    main()
