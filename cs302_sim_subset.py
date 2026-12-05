"""Download a small house-disjoint RoboTrack-15M subset for the fusion head."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
import numpy as np

from cs302_robotrack import store_npz

DATASET = "allenai/RoboTrack-15M"


def stage_clip(row, local_cache, root, points, seed, revision):
    name = f"house_{row['house_id']}_{row['episode']:02d}_{row['camera']}"
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    video = folder / "video.mp4"
    labels = folder / "point_tracks.npz"
    if not labels.exists() or not video.exists():
        video_path = hf_hub_download(DATASET, row["file_name"], repo_type="dataset",
                                     cache_dir=local_cache, revision=revision)
        label_path = hf_hub_download(DATASET, row["point_tracks_file"], repo_type="dataset",
                                      cache_dir=local_cache, revision=revision)
        rng = np.random.default_rng([seed, row["house_id"], row["episode"], int(row["camera"] == "wrist_camera")])
        with np.load(label_path) as data:
            coords = data["trajs_2d"]
            visible = data["visibility"] > 0.5
        eligible = np.isfinite(coords).all(axis=(0, 2)) & (visible.sum(0) >= 2)
        reappears = (visible[2:] & ~visible[1:-1] & visible.cumsum(0)[:-2].astype(bool)).any(0)
        hard = np.flatnonzero(eligible & reappears)
        regular = np.flatnonzero(eligible & ~reappears)
        hard_count = min(points // 2, len(hard))
        regular_count = min(points - hard_count, len(regular))
        chosen = np.sort(np.concatenate((rng.choice(hard, hard_count, replace=False),
                                         rng.choice(regular, regular_count, replace=False))))
        with TemporaryDirectory(dir=folder) as tmp:
            tmp_video = Path(tmp) / "video.mp4"
            shutil.copyfile(video_path, tmp_video)
            tmp_video.replace(video)
        store_npz(labels, trajs_2d=coords[:, chosen], visibility=visible[:, chosen])
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, required=True)
    parser.add_argument("--train-houses", type=int, default=16)
    parser.add_argument("--val-houses", type=int, default=4)
    parser.add_argument("--points", type=int, default=48)
    parser.add_argument("--seed", type=int, default=302)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    manifest = hf_hub_download(DATASET, "manifests/metadata_long.jsonl", repo_type="dataset",
                               cache_dir=args.hf_cache, revision=args.revision)
    by_house = {}
    for line in Path(manifest).read_text().splitlines():
        row = json.loads(line)
        by_house.setdefault(row["house_id"], {}).setdefault(row["episode"], []).append(row)
    rng = np.random.default_rng(args.seed)
    houses = rng.choice(sorted(by_house), args.train_houses + args.val_houses, replace=False)
    root = args.out / "clips"
    for split, selection in (("train", houses[:args.train_houses]), ("val", houses[args.train_houses:])):
        rows = []
        for house in selection:
            episodes = by_house[house]
            episode = int(rng.choice(sorted(episodes)))
            rows.extend(episodes[episode])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            names = list(pool.map(lambda row: stage_clip(row, args.hf_cache, root, args.points,
                                                         args.seed, args.revision), rows))
        (args.out / f"{split}.txt").write_text("\n".join(sorted(names)) + "\n")
        print(f"{split}: {len(names)} clips across {len(selection)} houses", flush=True)


if __name__ == "__main__":
    main()
