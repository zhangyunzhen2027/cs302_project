"""Recover point identities with DINOv2 memory and re-query a frozen CoTracker3."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cs302_consensus import metrics, write_report
from cs302_dino_adapter import DescriptorAdapter
from cs302_rematch import DinoMatcher, peak_offset, sample_grid
from cs302_robotrack import SIZE, VIS, make_base, records, store_npz
from robotrack import bench
from robotrack.metrics import THRESHOLDS

PIXEL_SCALE = 255 / (np.array(SIZE[::-1], dtype=np.float32) - 1)


def intervals(confidence, queries):
    """Find lost intervals and a short period where the point might reappear."""
    for point, query in enumerate(queries):
        lost = (confidence[:, point] < VIS) & (np.arange(len(confidence)) > query)
        edges = np.flatnonzero(np.diff(np.r_[False, lost, False]))
        for start, end in edges.reshape(-1, 2):
            if end - start >= 3:
                yield point, start, end


def sample_points(grid, frame_ids, xy):
    return F.normalize(sample_grid(grid[frame_ids], xy[:, None])[:, 0], dim=-1)


class AppearanceMemory:
    def __init__(self, encoder, frames, base, vis, queries, query_xy, adapter):
        self.grid = encoder.feature_grid(frames, intermediate=True)
        if adapter is not None:
            adapted = []
            for batch in self.grid.split(8):
                projected = adapter(batch.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                adapted.append(torch.cat((batch, projected), dim=1) * (0.5 ** 0.5))
            self.grid = torch.cat(adapted)
        self.device = encoder.device
        self.h, self.w = self.grid.shape[-2:]
        self.scale = self.grid.new_tensor([self.w / SIZE[1], self.h / SIZE[0]])
        self.base = torch.from_numpy(base).to(self.device)
        self.base_tokens = F.normalize(sample_grid(self.grid, self.to_grid(self.base)), dim=-1)
        self.initial = sample_points(self.grid, queries, self.to_grid(torch.from_numpy(query_xy).to(self.device)))
        self.query_xy = query_xy
        self.queries = queries
        self.vis = vis
        self.gray = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in frames]
        y, x = torch.meshgrid(torch.arange(self.h, device=self.device),
                              torch.arange(self.w, device=self.device), indexing="ij")
        self.patch_xy = torch.stack((x.ravel(), y.ravel()), dim=-1)

    def to_grid(self, xy):
        return (xy + 0.5) * self.scale - 0.5

    def references(self, point, start):
        query = self.queries[point]
        base = self.base_tokens[:, point]
        similarity = (base[query:start] @ self.initial[point]).cpu().numpy()
        good = np.flatnonzero((similarity > 0.50) & (self.vis[query:start, point] >= 0.8)) + query
        refs = [int(query)]
        for frame in good[::-1]:
            if all(abs(frame - r) >= 10 for r in refs):
                refs.append(int(frame))
            if len(refs) == 3:
                break
        ref_xy = self.base[refs, point].clone()
        ref_xy[0] = torch.from_numpy(self.query_xy[point]).to(self.device)
        ref_grid = self.to_grid(ref_xy)
        ref_tokens = sample_points(self.grid, refs, ref_grid)
        return refs, ref_xy, ref_grid, ref_tokens

    def retrieve(self, point, start, end):
        refs, ref_xy, ref_grid, ref_tokens = self.references(point, start)
        first = max(start, end - 80)
        last = min(len(self.vis), end + 18)
        frames = np.arange(first, last)
        descriptors = self.grid[first:last].flatten(2).transpose(1, 2)
        scores = descriptors @ ref_tokens.T
        best_ref = scores.argmax(dim=-1)
        similarity = 0.65 * scores.amax(dim=-1) + 0.35 * scores.mean(dim=-1)
        peak, index = similarity.max(dim=-1)
        patch = self.patch_xy[index]
        neighbors = (self.patch_xy[None, :, :] - patch[:, None, :]).abs().amax(dim=-1) <= 1
        margin = peak - similarity.masked_fill(neighbors, -1).amax(dim=-1)
        rows = torch.arange(len(frames), device=self.device)
        back_scores = torch.einsum("rdk,td->trk", self.grid[refs].flatten(2), descriptors[rows, index])
        cycle_errors = (self.patch_xy[back_scores.argmax(-1)] - ref_grid[None]).norm(dim=-1)
        chosen_ref = best_ref[rows, index]
        cycle = cycle_errors[rows, chosen_ref]
        baseline = (self.base_tokens[frames, point] @ ref_tokens.T).amax(-1)

        # Prefer a stable match over a single high-scoring frame.
        motion = (patch[1:] - patch[:-1]).float().norm(dim=-1)
        temporal_cost = torch.zeros_like(peak)
        temporal_cost[:-1] += motion.clamp_max(5) * 0.012
        temporal_cost[1:] += motion.clamp_max(5) * 0.012
        rank = peak + 0.4 * margin - 0.045 * cycle.clamp_max(6) - temporal_cost
        rank += 0.06 * torch.as_tensor(self.vis[frames, point], device=self.device)
        selected = int(rank.argmax())
        anchor = int(frames[selected])
        cx, cy = patch[selected].tolist()
        response = similarity[selected].reshape(self.h, self.w)
        dx = peak_offset(response[cy, max(0, cx - 1)], peak[selected],
                         response[cy, min(self.w - 1, cx + 1)], torch.tensor(0 < cx < self.w - 1, device=self.device))
        dy = peak_offset(response[max(0, cy - 1), cx], peak[selected],
                         response[min(self.h - 1, cy + 1), cx], torch.tensor(0 < cy < self.h - 1, device=self.device))
        xy = ((patch[selected].float() + torch.stack((dx, dy)) + 0.5) / self.scale - 0.5).cpu().numpy()
        ref_id = int(chosen_ref[selected])
        reference_xy = ref_xy[ref_id].cpu().numpy()
        xy, ncc = refine_patch(self.gray[refs[ref_id]], self.gray[anchor], reference_xy, xy)
        xy = np.clip(xy, 0, np.array(SIZE[::-1], dtype=np.float32) - 1)
        quality = np.array([peak[selected].item(), margin[selected].item(), cycle[selected].item(),
                            (peak[selected] - baseline[selected]).item(), ncc], np.float32)
        return anchor, xy, refs, ref_xy.cpu().numpy(), ref_tokens, quality

    def appearance(self, positions, reference_tokens):
        locations = self.to_grid(torch.from_numpy(positions).to(self.device))
        features = F.normalize(sample_grid(self.grid, locations[:, None])[:, 0], dim=-1)
        return (features @ reference_tokens.T).amax(dim=-1).cpu().numpy()


def refine_patch(reference, target, ref_xy, xy):
    size, radius = 15, 9
    template = cv2.getRectSubPix(reference, (size, size), tuple(ref_xy))
    if template.std() < 3:
        return xy, 0.0
    cx, cy = xy.round()
    side = size + 2 * radius
    patch = cv2.getRectSubPix(target, (side, side), (cx, cy))
    scores = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score >= 0.70:
        xy = np.array([cx + x - radius, cy + y - radius], dtype=np.float32)
    return xy, score


def run_backward(tracker, frames, anchors, positions):
    backward, back_visible = tracker(frames[::-1].copy(), positions, len(frames) - 1 - anchors)
    return backward[::-1], back_visible[::-1]


def loop_refine(tracker, frames, timestamps, xy, refs, ref_xy):
    """Move the seed so its backward path agrees with a trusted reference point."""
    step = 4.0
    offsets = np.array([[0, 0], [step, 0], [0, step]], dtype=np.float32)
    probes = (xy[:, None] + offsets).reshape(-1, 2)
    paths, visibility = run_backward(tracker, frames, timestamps.repeat(3), probes)
    updated = xy.copy()
    for i, (references, coordinates) in enumerate(zip(refs, ref_xy)):
        estimate = paths[references, 3 * i:3 * i + 3]
        confidence = visibility[references, 3 * i:3 * i + 3].min(axis=1)
        offset = coordinates - estimate[:, 0]
        residual = np.linalg.norm(offset * PIXEL_SCALE, axis=-1)
        nearest = int(np.argmin(residual + 8 * (1 - confidence)))
        if confidence[nearest] < 0.5 or references[nearest] >= timestamps[i]:
            continue
        jacobian = ((estimate[nearest, 1:] - estimate[nearest, :1]) / step).T
        singular = np.linalg.svd(jacobian, compute_uv=False)
        if singular[-1] < 0.20 or singular[0] > 4:
            continue
        correction = np.linalg.solve(jacobian.T @ jacobian + 0.12 * np.eye(2),
                                     jacobian.T @ offset[nearest])
        if 0.5 <= np.linalg.norm(correction) <= 16:
            updated[i] = np.clip(xy[i] + correction, [0, 0], np.array(SIZE[::-1]) - 1)
    return updated


def retrack(tracker, frames, anchors, positions):
    forward, visible = tracker(frames, positions, anchors)
    backward, back_visible = run_backward(tracker, frames, anchors, positions)
    return forward, visible, backward, back_visible


@torch.inference_mode()
def recover_clip(tracker, encoder, frames, clip, max_trials, refine, adapter):
    base, vis, queries = (clip[k] for k in ("base", "vis", "query_frames"))
    found = list(intervals(vis, queries))
    if not found:
        return {}
    # Consider the longest gaps first, retaining a fixed per-clip compute budget.
    found = sorted(found, key=lambda item: item[2] - item[1], reverse=True)[:max_trials]
    query_xy = clip["gt"][queries, np.arange(len(queries))]
    memory = AppearanceMemory(encoder, frames, base, vis, queries, query_xy, adapter)
    seeds = [memory.retrieve(*event) for event in found]
    points = np.array([event[0] for event in found])
    dino_t = np.array([seed[0] for seed in seeds])
    dino_xy = np.stack([seed[1] for seed in seeds])
    self_t = np.array([min(end, len(frames) - 1) for _, _, end in found])
    self_xy = base[self_t, points]
    result = {"events": np.array(found), "quality": np.stack([seed[-1] for seed in seeds])}
    for mode, timestamps, positions in (("dino", dino_t, dino_xy), ("self", self_t, self_xy)):
        references, ref_positions = [], []
        for point, event, seed in zip(points, found, seeds):
            if mode == "dino":
                refs, reference_xy = seed[2:4]
            else:
                start = event[1]
                t = np.arange(len(frames))
                trusted = np.flatnonzero((vis[:, point] >= 0.8) & (t >= queries[point]) & (t < start))
                refs = np.unique([queries[point], *trusted[-1:]])
                reference_xy = base[refs, point].copy()
                reference_xy[0] = query_xy[point]
            references.append(np.asarray(refs))
            ref_positions.append(reference_xy)
        if refine:
            positions = loop_refine(tracker, frames, timestamps, positions, references, ref_positions)
        track, prob, back, back_prob = retrack(tracker, frames, timestamps, positions)
        appearance, base_appearance, cycle = [], [], []
        for i, (point, refs, reference_xy) in enumerate(zip(points, references, ref_positions)):
            if mode == "dino":
                reference_tokens = seeds[i][4]
                appearance.append(memory.appearance(track[:, i], reference_tokens))
                base_appearance.append(memory.appearance(base[:, point], reference_tokens))
            cycle.append(min(np.linalg.norm((back[refs, i] - reference_xy) * PIXEL_SCALE, axis=-1)
                             + 8 * (1 - back_prob[refs, i])))
        arrays = {"t": timestamps, "tracks": track, "vis": prob, "cycle": np.array(cycle, np.float32)}
        if mode == "dino":
            arrays.update(appearance=np.stack(appearance, -1), base_appearance=np.stack(base_appearance, -1))
        for key, array in arrays.items():
            result[f"{mode}_{key}"] = array
    return result


def prepare(args):
    encoder = DinoMatcher(args.dino, args.device, batch_size=args.batch_size)
    tracker = make_base(args.cotracker_repo, "online", args.device)
    adapter = None
    if args.adapter:
        state = torch.load(args.adapter, weights_only=True, map_location="cpu")
        adapter = DescriptorAdapter(state["size"]).to(args.device).eval()
        adapter.load_state_dict(state["state"])
    for name, clip in records(args.input, args.clips):
        output = args.cache / f"{name}.npz"
        if output.exists():
            continue
        video = bench.load_clip(args.data_root / name, SIZE)
        if len(video.frames) != len(clip["base"]):
            raise ValueError(f"video length differs from cached predictions for {name}")
        candidates = recover_clip(tracker, encoder, video.frames, clip, args.max_trials, args.loop_refine, adapter)
        store_npz(output, **candidates)
        print(f"{name}: {len(candidates.get('events', []))} recovery attempts", flush=True)


def gate_inputs(clip, candidates, mode):
    events = candidates["events"]
    points = events[:, 0]
    original = clip["base"][:, points]
    proposals = candidates[f"{mode}_tracks"]
    base_vis = clip["vis"][:, points]
    alt_vis = candidates[f"{mode}_vis"]
    num_frames, num_events = base_vis.shape
    def as_time(array):
        return np.broadcast_to(array, (num_frames, num_events))

    age = np.arange(num_frames)[:, None] - candidates[f"{mode}_t"]
    features = [
        base_vis, alt_vis, alt_vis - base_vis, age.clip(-40, 80) / 40,
        np.linalg.norm((proposals - original) * PIXEL_SCALE, axis=-1).clip(0, 64) / 32,
        as_time(candidates[f"{mode}_cycle"].clip(0, 64) / 32),
    ]
    for track in (original, proposals):
        delta = np.diff(track, axis=0, prepend=track[:1]) * PIXEL_SCALE
        features.append(np.linalg.norm(delta, axis=-1).clip(0, 32) / 16)
    if mode == "dino":
        original_sim, proposal_sim = (candidates[f"dino_{key}"] for key in ("base_appearance", "appearance"))
        quality = candidates["quality"] / np.array([1, 0.15, 4, 0.35, 1], np.float32)
        features.extend((original_sim, proposal_sim, proposal_sim - original_sim))
        features.extend(as_time(q) for q in quality.T)
    return torch.tensor(np.stack(features, axis=0).transpose(2, 0, 1), dtype=torch.float32)


class TemporalGate(nn.Module):
    """Predict localization success for the original and restarted trajectories."""

    def __init__(self, input_size):
        super().__init__()
        self.input = nn.Conv1d(input_size, 32, 1)
        self.context = nn.Sequential(nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(),
                                     nn.Conv1d(32, 32, 5, dilation=2, padding=4), nn.ReLU())
        self.out = nn.Conv1d(32, 2, 1)

    def forward(self, x):
        x = F.relu(self.input(x))
        return self.out(x + self.context(x))


def fit_gate(args):
    data = {"self": [], "dino": []}
    for name, clip in records(args.input, args.clips):
        with np.load(args.cache / f"{name}.npz") as file:
            candidates = dict(file)
        if "events" not in candidates:
            continue
        points, _, end = candidates["events"].T
        visible = clip["visible"][:, points]
        original, gt = clip["base"][:, points], clip["gt"][:, points]
        t = np.arange(len(gt))[:, None]
        for mode in data:
            p = np.stack((original, candidates[f"{mode}_tracks"]), axis=0)
            dist = np.linalg.norm((p - gt) * PIXEL_SCALE, axis=-1)
            rate = (dist[..., None] < np.array(THRESHOLDS)).mean(-1) * visible
            valid = (t >= candidates[f"{mode}_t"]) & (t < end + 60)
            data[mode].append((gate_inputs(clip, candidates, mode),
                               torch.tensor(rate.transpose(2, 0, 1), dtype=torch.float32),
                               torch.from_numpy(valid.T[:, None])))
    models = {}
    for mode, examples in data.items():
        if not examples:
            raise ValueError(f"no recovery attempts available to train {mode}")
        torch.manual_seed(302)
        model = TemporalGate(examples[0][0].shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for _ in range(args.epochs):
            for index in torch.randperm(len(examples)).tolist():
                inputs, targets, valid = examples[index]
                if not valid.any():
                    continue
                loss = F.binary_cross_entropy_with_logits(model(inputs), targets, reduction="none")
                loss = (loss * valid).sum() / (2 * valid.sum())
                opt.zero_grad()
                loss.backward()
                opt.step()
        models[mode] = {"inputs": examples[0][0].shape[1], "state": model.state_dict()}
    args.gate.parent.mkdir(parents=True, exist_ok=True)
    torch.save(models, args.gate)


@torch.inference_mode()
def recover_positions(clip, candidates, mode, cycle_limit, advantage, gate=None):
    tracks, vis = clip["base"].copy(), clip["vis"].copy()
    if "events" not in candidates:
        return tracks, vis, 0
    proposals = candidates[f"{mode}_tracks"]
    confidence = candidates[f"{mode}_vis"]
    time = np.arange(len(vis))
    strength = np.full(vis.shape, -np.inf, dtype=np.float32)
    if gate is not None:
        success = gate(gate_inputs(clip, candidates, mode)).sigmoid().numpy()
    for i, (point, start, end) in enumerate(candidates["events"]):
        anchor = candidates[f"{mode}_t"][i]
        if candidates[f"{mode}_cycle"][i] > cycle_limit:
            continue
        if gate is None:
            dino_gap = candidates["dino_appearance"][:, i] - candidates["dino_base_appearance"][:, i] if mode == "dino" else 0
            quality = confidence[:, i] - clip["vis"][:, point] + 1.5 * dino_gap
            consistency = np.convolve(np.pad(quality, (2, 2), mode="edge"), np.ones(5) / 5, mode="valid")
        else:
            # A bad visible proposal adds a Jaccard false positive. Compare
            # expected utility against the proposal selected by the base tracker.
            original, alternate = 1.6 * success[i] - 0.6
            consistency = alternate - np.where(clip["vis"][:, point] >= VIS, original, 0)
        eligible = (
            (time >= max(anchor, start)) & (time < min(len(time), end + 60)) &
            (confidence[:, i] >= VIS) & (consistency >= advantage) & (consistency > strength[:, point])
        )
        tracks[eligible, point] = proposals[eligible, i]
        vis[eligible, point] = confidence[eligible, i]
        strength[eligible, point] = consistency[eligible]
    return tracks, vis, int(np.isfinite(strength).sum())


def score(args):
    rows = {key: [] for key in ("cotracker3", "self_requery", "dino_recovery")}
    if args.ablate_visibility:
        rows.update((key, []) for key in ("dino_recovery_position_only", "dino_recovery_visibility_only"))
    gates = {}
    if args.gate:
        for mode, state in torch.load(args.gate, weights_only=True, map_location="cpu").items():
            gates[mode] = TemporalGate(state["inputs"]).eval()
            gates[mode].load_state_dict(state["state"])
        rows.update((key, []) for key in ("self_requery_temporal", "dino_recovery_temporal"))
    for name, clip in records(args.input, args.clips):
        with np.load(args.cache / f"{name}.npz") as file:
            candidates = dict(file)
        gt = {**clip, "gt": clip["gt"] * PIXEL_SCALE}
        row = metrics(gt, clip["base"] * PIXEL_SCALE, clip["vis"], VIS)
        rows["cotracker3"].append({"clip": name, **row, "replaced": 0})
        for mode, label in (("self", "self_requery"), ("dino", "dino_recovery")):
            p, v, decisions = recover_positions(clip, candidates, mode, args.cycle_limit, args.advantage)
            row = metrics(gt, p * PIXEL_SCALE, v, VIS)
            rows[label].append({"clip": name, **row, "replaced": decisions})
            if mode == "dino" and args.ablate_visibility:
                for ablation, tracks, confidence in (
                    ("position_only", p, clip["vis"]), ("visibility_only", clip["base"], v),
                ):
                    row = metrics(gt, tracks * PIXEL_SCALE, confidence, VIS)
                    rows[f"{label}_{ablation}"].append({"clip": name, **row})
            if gates:
                p, v, decisions = recover_positions(clip, candidates, mode, args.cycle_limit,
                                                    args.gate_advantage, gates[mode])
                row = metrics(gt, p * PIXEL_SCALE, v, VIS)
                rows[f"{label}_temporal"].append({"clip": name, **row, "replaced": decisions})
    write_report(args.out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("prepare", prepare), ("fit-gate", fit_gate), ("score", score)):
        sub = commands.add_parser(name)
        sub.set_defaults(fn=fn)
        sub.add_argument("--input", type=Path, required=True)
        sub.add_argument("--cache", type=Path, required=True)
        sub.add_argument("--clips", type=Path)
        if name == "prepare":
            sub.add_argument("--data-root", type=Path, required=True)
            sub.add_argument("--cotracker-repo", type=Path, required=True)
            sub.add_argument("--dino", default="facebook/dinov2-small")
            sub.add_argument("--device", default="cuda")
            sub.add_argument("--batch-size", default=8, type=int)
            sub.add_argument("--max-trials", default=32, type=int)
            sub.add_argument("--loop-refine", action="store_true")
            sub.add_argument("--adapter", type=Path)
        elif name == "fit-gate":
            sub.add_argument("--gate", type=Path, required=True)
            sub.add_argument("--epochs", default=12, type=int)
        else:
            sub.add_argument("--out", type=Path, required=True)
            sub.add_argument("--gate", type=Path)
            sub.add_argument("--cycle-limit", default=12, type=float)
            sub.add_argument("--advantage", default=0.15, type=float)
            sub.add_argument("--gate-advantage", default=0.10, type=float)
            sub.add_argument("--ablate-visibility", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare" and args.max_trials < 1:
        parser.error("--max-trials must be positive")
    args.fn(args)


if __name__ == "__main__":
    main()
