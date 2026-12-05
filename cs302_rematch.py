"""Frozen DINOv2 matching and the point-wise fusion head."""

import torch
from torch import nn
from torch.nn import functional as F

FEATURES = (
    "visibility", "similarity", "margin", "cycle_error", "disagreement",
    "tracker_step", "match_step", "tracker_similarity", "time_since_query",
    "low_visibility_run", "recently_low_visibility",
)


class DinoMatcher:
    def __init__(self, checkpoint, device, size=(392, 518), batch_size=8):
        from transformers import Dinov2Model

        self.device = torch.device(device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = Dinov2Model.from_pretrained(checkpoint, dtype=dtype).to(device).eval()
        self.patch = self.model.config.patch_size
        if any(length % self.patch for length in size):
            raise ValueError("DINOv2 input dimensions must be divisible by its patch size")
        self.size = size
        self.batch_size = batch_size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    @torch.inference_mode()
    def feature_grid(self, frames, intermediate=False):
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)
        patch_h, patch_w = (length // self.patch for length in self.size)
        tokens = []
        for batch in frames.split(self.batch_size):
            batch = F.interpolate(batch.to(self.device).float() / 255, self.size,
                                  mode="bilinear", align_corners=False, antialias=True)
            batch = ((batch - self.mean) / self.std).to(self.model.dtype)
            output = self.model(batch, output_hidden_states=intermediate)
            current = F.normalize(output.last_hidden_state[:, 1:].float(), dim=-1)
            if intermediate:
                early = F.normalize(output.hidden_states[len(output.hidden_states) // 2][:, 1:].float(), dim=-1)
                current = torch.cat((early * 0.6, current * 0.8), dim=-1)
            tokens.append(current)
        tokens = torch.cat(tokens)
        return tokens.reshape(len(frames), patch_h, patch_w, -1).permute(0, 3, 1, 2).contiguous()

    @torch.inference_mode()
    def __call__(self, frames, query_xy, query_frames, tracks, visibility):
        device = self.device
        all_grid = self.feature_grid(frames)
        patch_h, patch_w = all_grid.shape[-2:]
        tokens = all_grid.flatten(2).transpose(1, 2)
        frame_h, frame_w = frames.shape[1:3]
        scale = tokens.new_tensor([self.size[1] / frame_w, self.size[0] / frame_h])
        p = torch.as_tensor(tracks, device=device, dtype=torch.float32)
        q = torch.as_tensor(query_xy, device=device, dtype=torch.float32)
        query_frames = torch.as_tensor(query_frames, device=device, dtype=torch.long)
        vis = torch.as_tensor(visibility, device=device, dtype=torch.float32)
        point_index = torch.arange(q.shape[0], device=device)

        # Pixel centers in the resized input, expressed in patch-grid coordinates.
        grid_query = (q + 0.5) * scale / self.patch - 0.5
        query_tokens = torch.empty((len(q), tokens.shape[-1]), device=device)
        for frame in query_frames.unique().tolist():
            mask = query_frames == frame
            query_tokens[mask] = sample_grid(all_grid[frame:frame + 1], grid_query[mask][None])[0]
        query_tokens = F.normalize(query_tokens, dim=-1)
        scores = tokens @ query_tokens.T
        grid_xy = torch.cartesian_prod(torch.arange(patch_h, device=device),
                                      torch.arange(patch_w, device=device)).flip(-1)
        peak, best = scores.max(dim=1)
        best_xy = grid_xy[best]
        nearby = (grid_xy[None, :, None, :] - best_xy[:, None]).abs().amax(-1) <= 1
        margin = peak - scores.masked_fill(nearby, -1).amax(1)

        def relative_score(dx, dy):
            x = (best_xy[..., 0] + dx).clamp(0, patch_w - 1)
            y = (best_xy[..., 1] + dy).clamp(0, patch_h - 1)
            return scores.gather(1, (y * patch_w + x)[:, None]).squeeze(1)

        refined = best_xy.float() + torch.stack([
            peak_offset(relative_score(-1, 0), peak, relative_score(1, 0),
                        (best_xy[..., 0] > 0) & (best_xy[..., 0] < patch_w - 1)),
            peak_offset(relative_score(0, -1), peak, relative_score(0, 1),
                        (best_xy[..., 1] > 0) & (best_xy[..., 1] < patch_h - 1)),
        ], dim=-1)
        match = ((refined + 0.5) * self.patch / scale - 0.5)

        selected = tokens[torch.arange(len(frames), device=device)[:, None], best]
        cycle = torch.empty_like(peak)
        for frame in query_frames.unique().tolist():
            mask = query_frames == frame
            back = (selected[:, mask] @ tokens[frame].T).argmax(dim=-1)
            cycle[:, mask] = (grid_xy[back] - grid_query[mask]).norm(dim=-1)
        match[query_frames, point_index] = q
        match_before_query = torch.arange(len(frames), device=device)[:, None] < query_frames
        match = torch.where(match_before_query[..., None], q, match)
        tracker_grid = (p + 0.5) * scale / self.patch - 0.5
        tracker_tokens = F.normalize(sample_grid(all_grid, tracker_grid), dim=-1)
        tracker_similarity = (tracker_tokens * query_tokens).sum(-1)
        time = torch.arange(len(frames), device=device)[:, None]
        last_visible = torch.where((vis >= 0.6) & (time >= query_frames), time, query_frames)
        last_visible = last_visible.cummax(dim=0).values
        low_run = (time - last_visible).clamp_min(0)
        recent_low = F.max_pool1d(F.pad((low_run > 0).T.float()[None], (7, 0)),
                                  kernel_size=8, stride=1)[0].T
        diagonal = (frame_h ** 2 + frame_w ** 2) ** 0.5
        features = torch.stack([
            vis, peak, margin, cycle, (match - p).norm(dim=-1) / diagonal,
            p.diff(dim=0, prepend=p[:1]).norm(dim=-1) / diagonal,
            match.diff(dim=0, prepend=match[:1]).norm(dim=-1) / diagonal,
            tracker_similarity, (time - query_frames).clamp_min(0) / 100,
            low_run / 10, recent_low,
        ], dim=-1)
        return match.cpu().numpy(), features.cpu().numpy()


def sample_grid(tokens, xy):
    _, _, height, width = tokens.shape
    scale = xy.new_tensor([width, height])
    coords = (2 * (xy + 0.5) / scale - 1).unsqueeze(1)
    return F.grid_sample(tokens, coords, padding_mode="border",
                         align_corners=False).squeeze(2).transpose(1, 2)


def peak_offset(left, center, right, interior):
    curvature = (2 * center - left - right).clamp_min(1e-6)
    return torch.where(interior, ((right - left) / (2 * curvature)).clamp(-0.5, 0.5), 0)


class FusionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(len(FEATURES)))
        self.register_buffer("std", torch.ones(len(FEATURES)))
        self.layers = nn.Sequential(nn.Linear(len(FEATURES), 32), nn.ReLU(),
                                    nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.constant_(self.layers[-1].bias, -3)

    def forward(self, features):
        return self.layers((features - self.mean) / self.std).sigmoid()
