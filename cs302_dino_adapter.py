"""Learn a small DINOv2 correspondence adapter from synthetic point tracks."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cs302_rematch import DinoMatcher, sample_grid
from cs302_robotrack import SIZE, records
from robotrack import bench


class DescriptorAdapter(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_size, 192), nn.GELU(), nn.Linear(192, 128))

    def forward(self, descriptors):
        return F.normalize(self.project(descriptors), dim=-1)


@torch.inference_mode()
def sample_pairs(grid, clip, rng, count):
    points = rng.integers(clip["visible"].shape[1], size=count)
    query, target = [], []
    for point in points:
        valid = np.flatnonzero(clip["visible"][:, point])
        i, j = sorted(rng.choice(valid, size=2, replace=False))
        query.append(i)
        target.append(j)
    xy_q = clip["gt"][query, points]
    xy_t = clip["gt"][target, points]
    angle = rng.uniform(0, 2 * np.pi, size=(count, 16))
    distance = np.exp(rng.uniform(np.log(5), np.log(85), size=angle.shape))
    offsets = np.stack((np.cos(angle), np.sin(angle)), axis=-1) * distance[..., None]
    targets = np.concatenate((xy_t[:, None], xy_t[:, None] + offsets), axis=1)
    edge = np.array(SIZE[::-1], dtype=np.float32)
    valid = ((targets >= 0) & (targets < edge)).all(-1)
    step = grid.new_tensor([grid.shape[-1] / SIZE[1], grid.shape[-2] / SIZE[0]])
    query_t = torch.tensor(xy_q[:, None], device=grid.device)
    target_t = torch.tensor(targets, dtype=torch.float32, device=grid.device)
    query_feat, target_feat = [], []
    for chunk in np.array_split(np.arange(count), max(1, (count + 31) // 32)):
        query_feat.append(sample_grid(grid[np.asarray(query)[chunk]], (query_t[chunk] + 0.5) * step - 0.5)[:, 0])
        target_feat.append(sample_grid(grid[np.asarray(target)[chunk]], (target_t[chunk] + 0.5) * step - 0.5))
    return (F.normalize(torch.cat(query_feat), dim=-1).half().cpu(),
            F.normalize(torch.cat(target_feat), dim=-1).half().cpu(),
            torch.from_numpy(valid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dino", default="facebook/dinov2-small")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples-per-clip", type=int, default=384)
    args = parser.parse_args()
    torch.manual_seed(302)
    rng = np.random.default_rng(302)
    dino = DinoMatcher(args.dino, "cuda")
    training = []
    for name, clip in records(args.input, args.clips):
        frames = bench.load_clip(args.data_root / name, SIZE).frames
        grid = dino.feature_grid(frames, intermediate=True)
        training.append(sample_pairs(grid, clip, rng, args.samples_per_clip))
        print(f"sampled {name}", flush=True)
    a, b, keep = (torch.cat(items) for items in zip(*training))
    adapter = DescriptorAdapter(a.shape[-1]).cuda()
    opt = torch.optim.AdamW(adapter.parameters(), lr=5e-4)
    for epoch in range(args.epochs):
        total = 0.0
        for batch in torch.randperm(len(a)).split(96):
            src, dst = a[batch].cuda().float(), b[batch].cuda().float()
            original_logits = (src[:, None] * dst).sum(-1)
            adapted_logits = (adapter(src)[:, None] * adapter(dst)).sum(-1)
            logits = (0.5 * (original_logits + adapted_logits) / 0.07).masked_fill(~keep[batch].cuda(), -1e4)
            loss = F.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long, device="cuda"))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        print(f"epoch {epoch + 1}: correspondence loss {total / len(a):.4f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"size": a.shape[-1], "state": adapter.cpu().state_dict()}, args.out)


if __name__ == "__main__":
    main()
