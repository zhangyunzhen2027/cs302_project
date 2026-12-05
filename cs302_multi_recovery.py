"""Search SAM regions for DINOv2 anchors and rank them with reverse tracking."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from cs302_consensus import write_report
from cs302_recovery import (
    PIXEL_SCALE, AppearanceMemory, intervals, loop_refine, recover_positions, refine_patch,
)
from cs302_rematch import DinoMatcher, peak_offset
from cs302_robotrack import SIZE, VIS, make_base, records, store_npz
from cs302_sam_recovery import clip_metrics, load_npz, load_sam, optimistic_bound
from robotrack import bench


DINO_SIZE = (392, 518)
PATCH_GRID = (28, 37)


def recovery_events(clip, max_trials):
    found = intervals(clip["vis"], clip["query_frames"])
    return sorted(found, key=lambda event: event[2] - event[1], reverse=True)[:max_trials]


def search_frames(start, end, n_frames):
    first, last = max(start, end - 80), min(n_frames - 1, end + 17)
    return np.unique(np.r_[np.arange(first, last + 1, 3), min(end, last), last])


@torch.inference_mode()
def sam_regions(predictor, frames, clip, events):
    needed = {}
    for point, start, end in events:
        for frame in search_frames(start, end, len(frames)):
            needed.setdefault(int(frame), set()).add(point)
    if not needed:
        return {"indices": np.empty((0, 2), np.int32), "regions": np.empty((0, *PATCH_GRID), bool)}
    points = sorted({point for point, _, _ in events})
    queries = clip["query_frames"][points]
    sampled = np.unique(np.r_[queries, list(needed), np.arange(queries.min(), max(needed) + 1, 4)])
    indices, regions = [], []
    with TemporaryDirectory(prefix="cs302-sam-region-") as tmp:
        for i, frame in enumerate(sampled):
            dest = Path(tmp) / f"{i:05}.jpg"
            if not cv2.imwrite(str(dest), cv2.cvtColor(frames[frame], cv2.COLOR_RGB2BGR)):
                raise OSError(f"failed to write {dest}")
        state = predictor.init_state(tmp, offload_video_to_cpu=True, async_loading_frames=True)
        for point, query in zip(points, queries):
            predictor.add_new_points_or_box(
                state, frame_idx=int(np.searchsorted(sampled, query)), obj_id=point,
                points=clip["gt"][query, point][None].copy(), labels=np.ones(1, dtype=np.int32),
            )
        for i, objects, scores in predictor.propagate_in_video(state):
            frame = int(sampled[i])
            if frame not in needed:
                continue
            selected = [j for j, point in enumerate(objects) if point in needed[frame]]
            masks = (scores[selected] > 0).float()
            fraction = masks.mean(dim=(1, 2, 3))
            pooled = F.adaptive_max_pool2d(masks, PATCH_GRID)
            # Preserve patch centers close to object silhouettes.
            expanded = F.max_pool2d(pooled, 3, stride=1, padding=1)
            valid = ((fraction >= 0.0002) & (fraction <= 0.65)).cpu().numpy()
            for offset, j in enumerate(selected):
                if not valid[offset]:
                    continue
                output = state["output_dict_per_obj"][j]
                data = output["cond_frame_outputs"].get(i)
                if data is None:
                    data = output["non_cond_frame_outputs"][i]
                if data["object_score_logits"].item() < 0:
                    continue
                indices.append((frame, objects[j]))
                regions.append(expanded[offset, 0].cpu().numpy() > 0)
        predictor.reset_state(state)
    return {"indices": np.array(indices, dtype=np.int32).reshape(-1, 2),
            "regions": np.array(regions, dtype=bool).reshape(-1, *PATCH_GRID)}


def prepare_masks(args):
    predictor = load_sam(args.sam_repo, args.sam_checkpoint)
    cv2.setNumThreads(2)
    for name, clip in records(args.input, args.clips):
        output = args.mask_cache / f"{name}.npz"
        if output.exists():
            continue
        events = recovery_events(clip, args.max_trials)
        video = bench.load_clip(args.data_root / name, SIZE) if events else None
        if video is not None and len(video.frames) != len(clip["base"]):
            raise ValueError(f"video length differs from cached predictions for {name}")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            masks = sam_regions(predictor, video.frames if video is not None else None, clip, events)
        store_npz(output, **masks)
        print(f"{name}: {len(masks['indices'])} usable SAM retrieval masks", flush=True)


@dataclass
class Seed:
    time: int
    patch: int
    xy: np.ndarray
    similarity: float
    feature_cycle: float


def select_peaks(heat, frames, patch_xy, count):
    """Select distinct space-time peaks on the DINOv2 patch grid."""
    remaining = heat.clone()
    time = torch.as_tensor(frames, device=heat.device)
    for _ in range(count):
        best = int(remaining.argmax())
        frame, patch = divmod(best, remaining.shape[1])
        if not torch.isfinite(remaining[frame, patch]):
            break
        yield frame, patch
        nearby_frames = (time - time[frame]).abs() <= 10
        nearby_patches = (patch_xy - patch_xy[patch]).abs().amax(-1) <= 2
        remaining.masked_fill_(nearby_frames[:, None] & nearby_patches, -torch.inf)


def candidate_pools(memory, event, regions, count):
    point, start, end = event
    frames = search_frames(start, end, len(memory.vis))
    refs, reference_xy, ref_grid, reference_tokens = memory.references(point, start)
    descriptors = memory.grid[frames].flatten(2).transpose(1, 2)
    affinity = descriptors @ reference_tokens.T
    best_score, best_ref = affinity.max(-1)
    similarity = 0.65 * best_score + 0.35 * affinity.mean(-1)
    heat = similarity + 0.06 * torch.as_tensor(memory.vis[frames, point], device=memory.device)[:, None]
    allowed = np.stack([regions.get((t, point), np.ones(PATCH_GRID, bool)) for t in frames])
    mask = torch.as_tensor(allowed.reshape(len(frames), -1), device=memory.device)
    constrained = heat.masked_fill(~mask, -torch.inf)
    global_peaks = list(select_peaks(heat, frames, memory.patch_xy, count))
    confined_peaks = list(select_peaks(constrained, frames, memory.patch_xy, count - 1))
    # Retain one unmasked alternative when SAM has drifted or is absent.
    # If that alternative was already selected, take the next masked peak.
    fallback = next((peak for peak in global_peaks if peak not in confined_peaks), None)
    if fallback is not None:
        confined_peaks.append(fallback)

    seeds = {}
    for row, patch in dict.fromkeys((*global_peaks, *confined_peaks)):
        x, y = memory.patch_xy[patch].tolist()
        response = similarity[row].reshape(memory.h, memory.w)
        center = response[y, x]
        dx = peak_offset(response[y, max(0, x - 1)], center, response[y, min(memory.w - 1, x + 1)],
                         torch.tensor(0 < x < memory.w - 1, device=memory.device))
        dy = peak_offset(response[max(0, y - 1), x], center, response[min(memory.h - 1, y + 1), x],
                         torch.tensor(0 < y < memory.h - 1, device=memory.device))
        patch_xy = memory.patch_xy[patch].float() + torch.stack((dx, dy))
        xy = ((patch_xy + 0.5) / memory.scale - 0.5).cpu().numpy()
        i = int(best_ref[row, patch])
        ref_xy = reference_xy[i].cpu().numpy()
        frame = int(frames[row])
        xy, _ = refine_patch(memory.gray[refs[i]], memory.gray[frame], ref_xy, xy)
        xy = np.clip(xy, 0, np.array(SIZE[::-1], dtype=np.float32) - 1)
        similarity_back = descriptors[row, patch] @ memory.grid[refs[i]].flatten(1)
        cycle = (memory.patch_xy[similarity_back.argmax()] - ref_grid[i]).norm()
        seeds[row, patch] = Seed(frame, patch, xy, float(center), float(cycle))
    pools = [[seeds[peak] for peak in peaks] for peaks in (global_peaks, confined_peaks)]
    return pools, np.array(refs), reference_xy.cpu().numpy(), reference_tokens


def batch_tracks(tracker, frames, times, xy, batch_size):
    predictions = [tracker(frames, xy[start:start + batch_size], times[start:start + batch_size])
                   for start in range(0, len(times), batch_size)]
    tracks, confidence = (np.concatenate(value, axis=1) for value in zip(*predictions))
    return tracks, confidence


def return_errors(tracks, confidence, references, reference_xy, event_ids):
    values = []
    for i, event in enumerate(event_ids):
        frame = references[event]
        error = np.linalg.norm((tracks[frame, i] - reference_xy[event]) * PIXEL_SCALE, axis=-1)
        error += 8 * (1 - confidence[frame, i])
        values.append((error.min(), np.median(error)))
    return np.asarray(values, dtype=np.float32)


@torch.inference_mode()
def generate(tracker, matcher, video, clip, masks, max_trials, count, batch_size):
    events = recovery_events(clip, max_trials)
    if not events:
        return {}
    base, vis, queries = (clip[k] for k in ("base", "vis", "query_frames"))
    qxy = clip["gt"][queries, np.arange(len(queries))]
    memory = AppearanceMemory(matcher, video, base, vis, queries, qxy, None)
    if (memory.h, memory.w) != PATCH_GRID:
        raise ValueError("DINOv2 patch grid does not match the SAM masks")
    regions = dict(zip(map(tuple, masks["indices"]), masks["regions"]))
    seeds, event_ids, refs, coords, ref_tokens = [], [], [], [], []
    branches = {"global": [], "sam": []}
    for event_id, event in enumerate(events):
        pools, reference, xy, tokens = candidate_pools(memory, event, regions, count)
        refs.append(reference)
        coords.append(xy)
        ref_tokens.append(tokens)
        index = {}
        for branch, pool in zip(branches, pools):
            ids = []
            for seed in pool:
                key = seed.time, seed.patch
                if key not in index:
                    index[key] = len(seeds)
                    seeds.append(seed)
                    event_ids.append(event_id)
                ids.append(index[key])
            branches[branch].append(ids)

    times = np.array([seed.time for seed in seeds])
    xy = np.stack([seed.xy for seed in seeds])
    # Retain exact query and reference frames in the backward pass.
    sparse = np.unique(np.r_[np.arange(0, times.max() + 1, 2), times, *refs])
    back_video = np.ascontiguousarray(video[sparse[::-1]])
    reverse_t = len(sparse) - 1 - np.searchsorted(sparse, times)
    sparse_refs = [np.searchsorted(sparse, reference) for reference in refs]

    def backward(t, p):
        tracks, confidence = batch_tracks(tracker, back_video, t, p, batch_size)
        return tracks[::-1], confidence[::-1]

    back, probability = backward(reverse_t, xy)
    errors = return_errors(back, probability, sparse_refs, coords, event_ids)
    feature_cycle = np.array([seed.feature_cycle for seed in seeds])
    appearance = np.array([seed.similarity for seed in seeds])
    earliest = np.array([events[event][1] for event in event_ids])
    rank = (0.8 * errors[:, 0] + 0.2 * errors[:, 1] + 1.4 * feature_cycle.clip(max=6)
            + 5 * (1 - appearance) + 0.03 * (times - earliest))
    winners = {mode: np.array([min(ids, key=lambda i: rank[i]) for ids in pools])
               for mode, pools in branches.items()}
    distinct = np.unique(np.concatenate(list(winners.values())))
    finalists = np.array(event_ids)[distinct]
    anchors = times[distinct]
    raw_backward = back[:, distinct]
    raw_probability = probability[:, distinct]

    def track_reversed(_frames, positions, queries):
        return batch_tracks(tracker, back_video, queries, positions, batch_size)

    # Use the same reverse features for the finite-difference correction and
    # the second cycle check. Only finalists need this cost.
    adjusted = loop_refine(track_reversed, video[sparse], np.searchsorted(sparse, anchors),
                           xy[distinct], [sparse_refs[i] for i in finalists], [coords[i] for i in finalists])
    back, probability = backward(reverse_t[distinct], adjusted)
    refined_error = return_errors(back, probability, sparse_refs, coords, finalists)[:, 0]
    improved = refined_error <= errors[distinct, 0]
    xy_final = np.where(improved[:, None], adjusted, xy[distinct])
    cycle_final = np.where(improved, refined_error, errors[distinct, 0])
    back = np.where(improved[None, :, None], back, raw_backward)
    probability = np.where(improved[None], probability, raw_probability)
    tracks, confidence = batch_tracks(tracker, video, anchors, xy_final, batch_size)
    out = {"events": np.asarray(events), "proposal_xy": xy, "proposal_t": times,
           "proposal_event": np.asarray(event_ids), "proposal_cycle": errors[:, 0]}
    for mode, indices in winners.items():
        local = np.searchsorted(distinct, indices)
        pools = np.full((len(events), count), -1, dtype=np.int32)
        for i, ids in enumerate(branches[mode]):
            pools[i, :len(ids)] = ids
        out.update({
            f"{mode}_pool": pools, f"{mode}_selected": indices,
            f"{mode}_t": anchors[local], f"{mode}_xy": xy_final[local],
            f"{mode}_tracks": tracks[:, local], f"{mode}_vis": confidence[:, local],
            f"{mode}_cycle": cycle_final[local],
            f"{mode}_appearance": np.stack([memory.appearance(tracks[:, j], ref_tokens[i])
                                             for i, j in enumerate(local)], axis=-1),
            f"{mode}_base_appearance": np.stack([memory.appearance(base[:, event[0]], tokens)
                                                  for event, tokens in zip(events, ref_tokens)], axis=-1),
        })
    # Test filling the short interval before a verified SAM seed with the
    # same backward path that was used for verification.
    local = np.searchsorted(distinct, winners["sam"])
    bidirectional = out["sam_tracks"].copy()
    bidirectional_vis = out["sam_vis"].copy()
    begin = np.maximum(out["sam_t"] - 16, np.asarray(events)[:, 1])
    for i, j in enumerate(local):
        span = np.arange(begin[i], anchors[j])
        for axis in range(2):
            bidirectional[span, i, axis] = np.interp(span, sparse, back[:, j, axis])
        bidirectional_vis[span, i] = np.interp(span, sparse, probability[:, j])
    out.update({
        "sam_fill_t": begin, "sam_fill_tracks": bidirectional, "sam_fill_vis": bidirectional_vis,
        "sam_fill_cycle": out["sam_cycle"], "sam_fill_base_appearance": out["sam_base_appearance"],
        "sam_fill_appearance": np.stack([memory.appearance(bidirectional[:, i], tokens)
                                          for i, tokens in enumerate(ref_tokens)], axis=-1),
    })
    return out


def prepare_candidates(args):
    matcher = DinoMatcher(args.dino, "cuda", size=DINO_SIZE)
    tracker = make_base(args.cotracker_repo, "online", "cuda", reuse_frame_encodings=True)
    cv2.setNumThreads(2)
    for name, clip in records(args.input, args.clips):
        output = args.cache / f"{name}.npz"
        if output.exists():
            continue
        masks = load_npz(args.mask_cache / f"{name}.npz")
        video = bench.load_clip(args.data_root / name, SIZE)
        if len(video.frames) != len(clip["base"]):
            raise ValueError(f"video length differs from cached predictions for {name}")
        data = generate(tracker, matcher, video.frames, clip, masks, args.max_trials, args.count, args.batch_size)
        store_npz(output, **data)
        print(f"{name}: {len(data.get('events', []))} events, {len(data.get('proposal_t', []))} proposals", flush=True)


def recovery_cache(data, mode):
    if not data:
        return {}
    keys = ("t", "tracks", "vis", "cycle", "appearance", "base_appearance")
    return {"events": data["events"], **{f"dino_{key}": data[f"{mode}_{key}"] for key in keys}}


def single_fallback(single, multi):
    """Carry the previous single-candidate seed into the reverse comparison."""
    if not single or not multi:
        return multi or single
    if not np.array_equal(single["events"], multi["events"]):
        raise ValueError("the single and multi-candidate caches use different recovery events")
    replace = multi["dino_cycle"] + 1.5 < single["dino_cycle"]
    chosen = {"events": single["events"]}
    for key, alternate in multi.items():
        if key == "events":
            continue
        if key == "dino_tracks":
            condition = replace[None, :, None]
        elif alternate.ndim == 2:
            condition = replace[None]
        else:
            condition = replace
        chosen[key] = np.where(condition, alternate, single[key])
    return chosen


def proposal_diagnostic(clip, data, mode):
    if not data:
        return {"events": 0, "candidate_hit_4px": 0, "ranked_hit_4px": 0, "selected_hit_4px": 0,
                "pool_differs_from_global": 0, "seed_differs_from_global": 0}
    point = data["events"][:, 0]
    pool = data[f"{mode}_pool"]
    targets = data["proposal_event"]
    t = data["proposal_t"]
    p = point[targets]
    dist = np.linalg.norm((data["proposal_xy"] - clip["gt"][t, p]) * PIXEL_SCALE, axis=-1)
    good = (dist < 4) & clip["visible"][t, p]
    selected_t = data[f"{mode}_t"]
    selected_dist = np.linalg.norm((data[f"{mode}_xy"] - clip["gt"][selected_t, point]) * PIXEL_SCALE, axis=-1)
    selected = (selected_dist < 4) & clip["visible"][selected_t, point]
    return {
        "events": len(point), "candidate_hit_4px": int((good[pool] & (pool >= 0)).any(-1).sum()),
        "ranked_hit_4px": int(good[data[f"{mode}_selected"]].sum()),
        "selected_hit_4px": int(selected.sum()),
        "pool_differs_from_global": int((np.sort(pool, axis=1) != np.sort(data["global_pool"], axis=1)).any(-1).sum()),
        "seed_differs_from_global": int((data[f"{mode}_selected"] != data["global_selected"]).sum()),
    }


def finalist_bound(clip, candidate):
    """Score an oracle picking between all available finalist trajectories."""
    positions = clip["base"].copy()
    base_vis = clip["vis"] >= VIS
    proposed = np.zeros_like(base_vis)
    if "events" not in candidate:
        return optimistic_bound(clip, positions, base_vis, proposed)
    time = np.arange(len(positions))
    gt = clip["gt"]
    error = np.full(base_vis.shape, np.inf, dtype=np.float32)
    for i, (point, start, end) in enumerate(candidate["events"]):
        coords = candidate["dino_tracks"][:, i]
        dist = np.linalg.norm((coords - gt[:, point]) * PIXEL_SCALE, axis=-1)
        allowed = ((time >= max(start, candidate["dino_t"][i])) & (time < end + 60)
                   & (candidate["dino_vis"][:, i] >= VIS))
        better = allowed & (dist < error[:, point])
        positions[better, point] = coords[better]
        error[better, point] = dist[better]
        proposed[:, point] |= allowed & ~base_vis[:, point]
    return optimistic_bound(clip, positions, base_vis, proposed)


def calibrate(args):
    grid = {(cycle, advantage): [] for cycle in (5, 8, 12)
            for advantage in (0.15, 0.25, 0.4, 0.6)}
    for name, clip in records(args.input, args.clips):
        data = load_npz(args.cache / f"{name}.npz")
        candidate = recovery_cache(data, "sam")
        for (cycle, advantage), rows in grid.items():
            tracks, vis, _ = recover_positions(clip, candidate, "dino", cycle, advantage)
            rows.append(clip_metrics(clip, tracks, vis)["aj"])
    settings = [{"cycle_limit": cycle, "advantage": advantage, "aj": 100 * float(np.mean(rows))}
                for (cycle, advantage), rows in grid.items()]
    best = max(settings, key=lambda setting: setting["aj"])
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(json.dumps({**best, "grid": settings}, indent=2) + "\n")
    print(f"Pilot calibration: {best}")


def score(args):
    rows = {mode: [] for mode in ("cotracker3", "single_candidate", "global_multi", "sam_multi",
                                  "sam_multi_fill", "sam_multi_with_single_fallback")}
    calibrated = json.loads(args.config.read_text()) if args.config else None
    if calibrated:
        rows["sam_multi_calibrated"] = []
    for name, clip in records(args.input, args.clips):
        data = load_npz(args.cache / f"{name}.npz")
        single = load_npz(args.single / f"{name}.npz")
        sam = recovery_cache(data, "sam")
        rows["cotracker3"].append({"clip": name, **clip_metrics(clip, clip["base"], clip["vis"])})
        variants = [("single_candidate", single),
                    ("global_multi", recovery_cache(data, "global")),
                    ("sam_multi", sam),
                    ("sam_multi_fill", recovery_cache(data, "sam_fill")),
                    ("sam_multi_with_single_fallback", single_fallback(single, sam))]
        if calibrated:
            variants.append(("sam_multi_calibrated", recovery_cache(data, "sam")))
        for method, candidate in variants:
            cycle, advantage = args.cycle_limit, args.advantage
            if method == "sam_multi_calibrated":
                cycle, advantage = calibrated["cycle_limit"], calibrated["advantage"]
            tracks, vis, updated = recover_positions(clip, candidate, "dino", cycle, advantage)
            new = (clip["vis"] < VIS) & (vis >= VIS)
            hidden = new & ~clip["visible"]
            result = {"clip": name, **clip_metrics(clip, tracks, vis), "replaced": updated,
                      "new_visible": int(new.sum()), "false_visible": int(hidden.sum()),
                      "finalist_oracle_aj": finalist_bound(clip, candidate)}
            if method.endswith("_multi"):
                result.update(proposal_diagnostic(clip, data, method.split("_")[0]))
            rows[method].append(result)
    write_report(args.out, rows)
    for mode, results in rows.items():
        if mode != "cotracker3":
            print(mode, {key: sum(row[key] for row in results)
                         for key in ("new_visible", "false_visible", "events", "candidate_hit_4px", "ranked_hit_4px",
                                     "selected_hit_4px",
                                     "pool_differs_from_global", "seed_differs_from_global")
                         if key in results[0]})
            print(f"{mode} finalist oracle: {100 * np.mean([row['finalist_oracle_aj'] for row in results]):.3f} AJ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("prepare-masks", prepare_masks), ("prepare-candidates", prepare_candidates),
                     ("calibrate", calibrate), ("score", score)):
        sub = commands.add_parser(name)
        sub.set_defaults(fn=fn)
        for key in ("input", "clips"):
            sub.add_argument(f"--{key}", required=True, type=Path)
        if name == "score":
            for key in ("cache", "single", "out"):
                sub.add_argument(f"--{key}", required=True, type=Path)
            sub.add_argument("--cycle-limit", type=float, default=12)
            sub.add_argument("--advantage", type=float, default=0.15)
            sub.add_argument("--config", type=Path)
        elif name == "calibrate":
            sub.add_argument("--cache", required=True, type=Path)
            sub.add_argument("--config", required=True, type=Path)
        else:
            for key in ("mask-cache", "data-root"):
                sub.add_argument(f"--{key}", required=True, type=Path)
            sub.add_argument("--max-trials", type=int, default=32)
            if name == "prepare-masks":
                sub.add_argument("--sam-repo", required=True, type=Path)
                sub.add_argument("--sam-checkpoint", required=True, type=Path)
            else:
                sub.add_argument("--cache", required=True, type=Path)
                sub.add_argument("--cotracker-repo", required=True, type=Path)
                sub.add_argument("--dino", default="facebook/dinov2-small")
                sub.add_argument("--count", type=int, default=4)
                sub.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.command == "prepare-candidates" and (args.count < 2 or args.batch_size < 1):
        parser.error("candidate count must be at least two, and batch size must be positive")
    args.fn(args)


if __name__ == "__main__":
    main()
