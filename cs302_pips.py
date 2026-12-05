"""PIPs (ECCV 2022) visibility-aware chaining on RoboTrack-Bench queries."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cs302_robotrack import SIZE, read_names, store_npz
from robotrack import bench

PIPS_SIZE = (360, 640)
WINDOW = 8


class WindowFeatures(nn.Module):
    """Reuse the frame-wise CNN output across overlapping PIPs windows."""

    def forward(self, frames):
        return self.value


class PipsTracker:
    def __init__(self, repo, checkpoint):
        sys.path.insert(0, str(repo.resolve()))
        from nets.pips import Pips

        self.model = Pips(stride=4).cuda().eval()
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights["model_state_dict"])
        self.encoder = self.model.fnet
        self.model.fnet = WindowFeatures()

    @torch.inference_mode()
    def __call__(self, frames, query_xy, query_frames):
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)
        scale = torch.tensor([(PIPS_SIZE[1] - 1) / (frames.shape[-1] - 1),
                              (PIPS_SIZE[0] - 1) / (frames.shape[-2] - 1)], device="cuda")
        rgbs, encoded = [], []
        for batch in frames.split(16):
            batch = F.interpolate(batch.cuda().float(), PIPS_SIZE, mode="bilinear", align_corners=True)
            rgbs.append(batch)
            encoded.append(self.encoder(2 * batch / 255 - 1))
        rgbs, encoded = torch.cat(rgbs), torch.cat(encoded)
        n = len(query_xy)
        trajectory = torch.zeros((len(frames), n, 2), device="cuda")
        visibility = torch.zeros((len(frames), n), device="cuda")
        trajectory[query_frames, np.arange(n)] = torch.from_numpy(query_xy).cuda() * scale
        carried = torch.empty((n, self.model.latent_dim), device="cuda")
        anchors = query_frames.copy()
        while (anchors < len(frames)).any():
            start = int(anchors.min())
            points = np.flatnonzero(anchors == start)
            valid = min(WINDOW, len(frames) - start)
            feature_window = encoded[start:start + valid]
            rgb_window = rgbs[start:start + valid]
            if valid < WINDOW:
                feature_window = torch.cat((feature_window, feature_window[-1:].expand(WINDOW - valid, -1, -1, -1)))
                rgb_window = torch.cat((rgb_window, rgb_window[-1:].expand(WINDOW - valid, -1, -1, -1)))
            self.model.fnet.value = feature_window
            try:
                # Initial points need their own sampled feature. Continued tracks reuse
                # their query feature, as in the authors' long-video demo.
                initialized = query_frames[points] != start
                for batch in (points[~initialized], points[initialized]):
                    if not len(batch):
                        continue
                    feat = carried[batch][None] if query_frames[batch[0]] != start else None
                    pred, _, logit, feature, _ = self.model(
                        trajectory[start, batch][None], rgb_window[None],
                        feat_init=feat, iters=6, return_feat=True,
                    )
                    prob = logit[0, :valid].sigmoid()
                    trajectory[start:start + valid, batch] = pred[-1][0, :valid]
                    visibility[start:start + valid, batch] = prob
                    carried[batch] = feature[0]
                    if start + valid == len(frames):
                        anchors[batch] = len(frames)
                    else:
                        anchors[batch] = start + next_anchor(prob.cpu().numpy())
            finally:
                del self.model.fnet.value
        trajectory[query_frames, np.arange(n)] = torch.from_numpy(query_xy).cuda() * scale
        visibility[query_frames, np.arange(n)] = 1
        return (trajectory / scale).cpu().numpy(), visibility.cpu().numpy()


def next_anchor(prob):
    anchors = []
    for point in prob.T:
        # Match the demo's rightmost confident anchor, lowering 0.90 in 0.02
        # steps if none passes. Frame 1 is excluded by the demo's bound.
        best = float(point[2:].max())
        steps = max(0, math.floor((0.9 - best) / 0.02) + 1)
        threshold = 0.9 - 0.02 * steps
        passing = np.flatnonzero(point[2:] > threshold)
        anchors.append(2 + (passing[-1] if passing.size else np.argmax(point[2:])))
    return np.array(anchors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", type=Path)
    parser.add_argument("--skip-missing-egoexo4d", action="store_true")
    args = parser.parse_args()
    clips = bench.list_clips(args.data_root, skip_missing_egoexo4d=args.skip_missing_egoexo4d)
    names = read_names(args.clips)
    if names:
        if missing := names - {path.name for path in clips}:
            raise ValueError(f"clips unavailable: {', '.join(sorted(missing))}")
        clips = [path for path in clips if path.name in names]
    tracker = PipsTracker(args.repo, args.checkpoint)
    for i, path in enumerate(clips, 1):
        out = args.out / f"{path.name}.npz"
        if out.exists():
            continue
        clip = bench.load_clip(path, SIZE)
        query_frames = clip.visible.argmax(0)
        query_xy = clip.tracks[query_frames, np.arange(len(query_frames))]
        tracks, visibility = tracker(clip.frames, query_xy, query_frames)
        store_npz(out, tracks=tracks, visibility_prob=visibility)
        print(f"[{i}/{len(clips)}] {path.name} ({len(clip.frames)} frames)", flush=True)


if __name__ == "__main__":
    main()
