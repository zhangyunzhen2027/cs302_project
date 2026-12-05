"""Cache frozen tracker outputs, fit the fusion head, and score RoboTrack-Bench."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from cs302_rematch import FEATURES, DinoMatcher, FusionHead
from robotrack import bench, evaluate
from robotrack.metrics import THRESHOLDS, tapvid_metrics

SIZE = (384, 512)
VIS = evaluate.VIS_THRESHOLD


def store_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open("wb") as file:
            np.savez_compressed(file, **arrays)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def cached_base(path, source_size):
    with np.load(path) as saved:
        source_h, source_w = source_size
        scale = np.array([(SIZE[1] - 1) / (source_w - 1), (SIZE[0] - 1) / (source_h - 1)], np.float32)
        return saved["tracks"] * scale, saved["visibility_prob"].astype(np.float32)


def alternate_base(args, name):
    import cv2

    video = cv2.VideoCapture(str(args.data_root / name / "video.mp4"))
    try:
        size = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    finally:
        video.release()
    if min(size) <= 1:
        raise ValueError(f"could not read source dimensions for {name}")
    return cached_base(args.second_base / f"{name}.npz", size)


class CachedFrameEncoder(torch.nn.Module):
    """Reuse an unchanged video's frozen encoder outputs across query batches."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.frames = None
        self.features = {}

    def begin(self, frames):
        if frames is not self.frames:
            self.frames = frames
            self.features.clear()
        self.offset = 0

    def forward(self, images):
        key = (self.offset, tuple(images.shape), images.dtype)
        self.offset += len(images)
        if key not in self.features:
            self.features[key] = self.encoder(images)
        return self.features[key]


def make_base(repo, mode, device, reuse_frame_encodings=False):
    import sys

    sys.path.insert(0, str(repo.resolve()))
    from cotracker.models.evaluation_predictor import EvaluationPredictor

    model = torch.hub.load(str(repo.resolve()), f"cotracker3_{mode}", source="local").model
    predictor = EvaluationPredictor(model, interp_shape=SIZE, grid_size=5, local_grid_size=0,
                                    single_point=False, n_iters=6).to(device).eval()
    encoder = None
    if reuse_frame_encodings:
        encoder = CachedFrameEncoder(model.fnet).eval()
        model.fnet = encoder

    @torch.inference_mode()
    def track(frames, query_xy, query_frames):
        if encoder is not None:
            encoder.begin(frames)
        x = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].to(device).float()
        queries = np.column_stack((query_frames, query_xy)).astype(np.float32)
        trajs, vis = predictor(x, torch.from_numpy(queries)[None].to(device))
        return trajs[0].cpu().numpy(), vis[0].float().cpu().numpy()

    return track


def prepare(args):
    clips = bench.list_clips(args.data_root, skip_missing_egoexo4d=args.skip_missing_egoexo4d)
    names = read_names(args.clips)
    if names:
        missing = names - {clip.name for clip in clips}
        if missing:
            raise ValueError(f"clips unavailable: {', '.join(sorted(missing))}")
        clips = [clip for clip in clips if clip.name in names]
    if not clips:
        raise ValueError(f"no labeled clips at {args.data_root}")
    matcher = DinoMatcher(args.dino, args.device, args.dino_size, args.batch_size)
    tracker = None if args.base_predictions else make_base(args.cotracker_repo, args.mode, args.device)
    for i, path in enumerate(clips, 1):
        out = args.cache / f"{path.name}.npz"
        if out.exists() and not args.overwrite:
            continue
        clip = bench.load_clip(path, SIZE)
        query_frames = clip.visible.argmax(0)
        query_xy = clip.tracks[query_frames, np.arange(len(query_frames))]
        if args.base_predictions:
            base, vis = cached_base(args.base_predictions / out.name, clip.source_size)
        else:
            base, vis = tracker(clip.frames, query_xy, query_frames)
        if base.shape != clip.tracks.shape or vis.shape != clip.visible.shape:
            raise ValueError(f"{path.name}: cached CoTracker3 predicts a different clip or point set")
        match, features = matcher(clip.frames, query_xy, query_frames, base, vis)
        store_npz(out, base=base, vis=vis, match=match, features=features, gt=clip.tracks,
                  visible=clip.visible, query_frames=query_frames, feature_names=np.array(FEATURES))
        print(f"[{i}/{len(clips)}] {path.name} ({len(clip.frames)} frames)", flush=True)


def read_names(path):
    if path is None:
        return set()
    names = set(path.read_text().split())
    if not names:
        raise ValueError(f"no clip IDs in {path}")
    return names


def records(cache, paths):
    available = {p.stem: p for p in cache.glob("*.npz")}
    names = read_names(paths) if paths else set(available)
    if missing := names - available.keys():
        raise ValueError(f"missing cache files: {', '.join(sorted(missing)[:10])}")
    if not names:
        raise ValueError(f"no cached clips in {cache}")
    for name in sorted(names):
        with np.load(available[name]) as data:
            if tuple(data["feature_names"]) != FEATURES:
                raise ValueError(f"unexpected feature layout in {available[name]}")
            yield name, dict(data)


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    x, base, match, gt = [], [], [], []
    for _, clip in records(args.cache, args.clips):
        valid = clip["visible"] & (np.arange(len(clip["visible"]))[:, None] > clip["query_frames"])
        valid = np.flatnonzero(valid)
        if len(valid) > args.samples_per_clip:
            valid = rng.choice(valid, args.samples_per_clip, replace=False)
        x.append(clip["features"].reshape(-1, len(FEATURES))[valid])
        for rows, key in ((base, "base"), (match, "match"), (gt, "gt")):
            rows.append(clip[key].reshape(-1, 2)[valid])
    x, base, match, gt = [torch.from_numpy(np.concatenate(rows)).float() for rows in (x, base, match, gt)]
    model = FusionHead()
    model.mean.copy_(x.mean(0))
    model.std.copy_(x.std(0).clamp_min(1e-4))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in range(args.epochs):
        total = 0.0
        for batch in torch.randperm(len(x)).split(1024):
            pred = torch.lerp(base[batch], match[batch], model(x[batch]))
            loss = F.l1_loss(pred, gt[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        print(f"epoch {epoch + 1}: train L1 {total / len(x):.4f} px", flush=True)
    args.head.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.head)


def train_visibility(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    fusion = FusionHead().eval()
    fusion.load_state_dict(torch.load(args.head, weights_only=True, map_location="cpu"))
    samples, targets = [], []
    to_eval = torch.tensor([255 / (SIZE[1] - 1), 255 / (SIZE[0] - 1)])
    for _, clip in records(args.cache, args.clips):
        usable = np.arange(len(clip["visible"]))[:, None] > clip["query_frames"]
        index = np.flatnonzero(usable)
        if len(index) > args.samples_per_clip:
            index = rng.choice(index, args.samples_per_clip, replace=False)
        features = torch.from_numpy(clip["features"].reshape(-1, len(FEATURES))[index])
        base, match, gt = (torch.from_numpy(clip[key].reshape(-1, 2)[index]) for key in ("base", "match", "gt"))
        with torch.no_grad():
            pos = torch.lerp(base, match, fusion(features))
        error = ((pos - gt) * to_eval).norm(dim=-1)
        localization = (error[:, None] < torch.tensor(THRESHOLDS)).float().mean(dim=1)
        targets.append(localization * torch.from_numpy(clip["visible"].ravel()[index]))
        samples.append(features)
    x, y = torch.cat(samples), torch.cat(targets)
    model = FusionHead()
    model.mean.copy_(x.mean(0))
    model.std.copy_(x.std(0).clamp_min(1e-4))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in range(args.epochs):
        total = 0.0
        for batch in torch.randperm(len(x)).split(1024):
            loss = F.binary_cross_entropy(model(x[batch]).squeeze(-1), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        print(f"visibility epoch {epoch + 1}: train BCE {total / len(x):.4f}", flush=True)
    args.visibility_head.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.visibility_head)


def score(args):
    methods = {key: [] for key in ("cotracker3", "dinov2_direct", "fixed_fusion")}
    model = None
    if args.head:
        model = FusionHead().eval()
        model.load_state_dict(torch.load(args.head, weights_only=True, map_location="cpu"))
        methods["learned_fusion"] = []
    visibility_head = None
    if args.visibility_head:
        visibility_head = FusionHead().eval()
        visibility_head.load_state_dict(torch.load(args.visibility_head, weights_only=True, map_location="cpu"))
        methods["learned_fusion_with_visibility"] = []
    if args.pips_predictions:
        methods["pips"] = []
    if args.second_base:
        methods["cotracker3_second"] = []
    if args.base_threshold is not None:
        methods["cotracker3_threshold_only"] = []
    for name, clip in records(args.cache, args.clips):
        base, match, vis, features = (clip[k] for k in ("base", "match", "vis", "features"))
        query_frames, visible, gt = (clip[k] for k in ("query_frames", "visible", "gt"))
        sim, margin, cycle = (features[..., FEATURES.index(key)] for key in ("similarity", "margin", "cycle_error"))
        dino_visible = (sim >= args.similarity) & (margin >= args.margin) & (cycle <= args.cycle)
        tracks = {
            "cotracker3": (base, vis),
            "dinov2_direct": (match, dino_visible),
            "fixed_fusion": (base + args.weight * (match - base), vis),
        }
        if args.base_threshold is not None:
            tracks["cotracker3_threshold_only"] = (base, vis >= args.base_threshold)
        if model is not None:
            with torch.inference_mode():
                weight = model(torch.from_numpy(features)).numpy()
                fused = base + weight * (match - base)
                tracks["learned_fusion"] = (fused, vis)
                if visibility_head is not None:
                    reliability = visibility_head(torch.from_numpy(features)).numpy()[..., 0]
                    # Blend toward the original confidence to limit simulation-to-real shifts.
                    adjusted = vis + args.visibility_weight * (reliability - vis)
                    tracks["learned_fusion_with_visibility"] = (fused, adjusted >= args.visibility_threshold)
        if args.pips_predictions:
            with np.load(args.pips_predictions / f"{name}.npz") as pred:
                tracks["pips"] = pred["tracks"], pred["visibility_prob"]
        if args.second_base:
            tracks["cotracker3_second"] = alternate_base(args, name)

        time = np.arange(len(visible))[:, None]
        after_query = time > query_frames
        lost = (~visible & after_query).cumsum(axis=0) > 0
        occluded_prev = np.vstack((np.zeros_like(visible[:1]), ~visible[:-1]))
        reappeared = visible & occluded_prev & lost
        scale = np.array([(SIZE[1] - 1) / 255, (SIZE[0] - 1) / 255])
        for method, (pos, confidence) in tracks.items():
            result = tapvid_metrics(query_frames, ~visible.T, gt.transpose(1, 0, 2),
                                    (confidence < VIS).T, pos.transpose(1, 0, 2), SIZE)
            dist = np.linalg.norm((gt[reappeared] - pos[reappeared]) / scale, axis=-1)
            correct = sum(int((dist < threshold).sum()) for threshold in THRESHOLDS)
            methods[method].append({"clip": name, **result, "reappearance_count": len(dist),
                                    "reappearance_correct": correct})

    results = {}
    for method, rows in methods.items():
        means = {key: 100 * float(np.mean([r[key] for r in rows])) for key in ("aj", "d_avg", "oa")}
        count = sum(r["reappearance_count"] for r in rows)
        means["reappearance_d_avg"] = (
            100 * sum(r["reappearance_correct"] for r in rows) / (len(THRESHOLDS) * count) if count else None
        )
        results[method] = {"mean": means, "n_clips": len(rows), "n_reappearances": count, "clips": rows}
        print(f"{method:20s} {len(rows):3d} clips  " + "  ".join(f"{k}={v:.3f}" for k, v in means.items() if v is not None))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("prepare", prepare), ("train", train), ("train-visibility", train_visibility), ("score", score)):
        sub = commands.add_parser(name)
        sub.set_defaults(fn=fn)
        sub.add_argument("--cache", type=Path, required=True)
        sub.add_argument("--clips", type=Path, help="File listing the clip IDs to use")
        if name == "prepare":
            sub.add_argument("--data-root", type=Path, required=True)
            source = sub.add_mutually_exclusive_group(required=True)
            source.add_argument("--base-predictions", type=Path)
            source.add_argument("--cotracker-repo", type=Path)
            sub.add_argument("--mode", choices=("online", "offline"), default="online")
            sub.add_argument("--dino", default="facebook/dinov2-small")
            sub.add_argument("--dino-size", nargs=2, type=int, default=(392, 518), metavar=("H", "W"))
            sub.add_argument("--device", default="cuda")
            sub.add_argument("--batch-size", type=int, default=8)
            sub.add_argument("--skip-missing-egoexo4d", action="store_true")
            sub.add_argument("--overwrite", action="store_true")
        elif name in ("train", "train-visibility"):
            sub.add_argument("--head", type=Path, required=True)
            sub.add_argument("--epochs", type=int, default=12)
            sub.add_argument("--seed", type=int, default=302)
            sub.add_argument("--samples-per-clip", type=int, default=3000)
            if name == "train-visibility":
                sub.add_argument("--visibility-head", type=Path, required=True)
        else:
            sub.add_argument("--head", type=Path)
            sub.add_argument("--visibility-head", type=Path)
            sub.add_argument("--visibility-weight", type=float, default=0.5)
            sub.add_argument("--visibility-threshold", type=float, default=VIS)
            sub.add_argument("--base-threshold", type=float, help="Add a CoTracker3 threshold-only control")
            sub.add_argument("--pips-predictions", type=Path)
            sub.add_argument("--second-base", type=Path)
            sub.add_argument("--data-root", type=Path, help="Required with --second-base")
            sub.add_argument("--out", type=Path, required=True)
            sub.add_argument("--weight", type=float, default=0.15)
            sub.add_argument("--similarity", type=float, default=0.55)
            sub.add_argument("--margin", type=float, default=0.025)
            sub.add_argument("--cycle", type=float, default=1.5)
    args = parser.parse_args()
    if args.command == "score" and args.second_base and args.data_root is None:
        parser.error("--second-base requires --data-root")
    if args.command == "score" and args.visibility_head and not args.head:
        parser.error("--visibility-head requires --head")
    args.fn(args)


if __name__ == "__main__":
    main()
