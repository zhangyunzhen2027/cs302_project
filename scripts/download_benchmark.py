"""Fetch the pinned RoboTrack-Bench videos and annotations used in the project."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]
DATASET = "allenai/RoboTrack-Bench"
REVISION = "e2553502951f3844a05e11bc217843844fc3d5ed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "inputs" / "RoboTrack-Bench")
    parser.add_argument("--public", action="store_true", help="Fetch the complete public-video split")
    args = parser.parse_args()
    if args.public:
        patterns = ["*/video.mp4", "*/point_tracks.npz", "egoexo4d_clips.csv"]
    else:
        lists = [ROOT / "data" / "splits" / f"recovery-{split}-clips.txt" for split in ("pilot", "check")]
        ids = sorted({name for manifest in lists for name in manifest.read_text().splitlines() if name})
        patterns = [f"{name}/{file}" for name in ids for file in ("video.mp4", "point_tracks.npz")]
    path = snapshot_download(DATASET, repo_type="dataset", revision=REVISION, local_dir=args.out,
                             allow_patterns=patterns)
    print(path)


if __name__ == "__main__":
    main()
