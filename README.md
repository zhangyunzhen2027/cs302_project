# Point Tracking on RoboTrack-Bench

CS302 course project by Xintong Zhang and Yunzhen Zhang.

Given a video and a query pixel in one frame, we estimate the pixel's position and visibility in later frames. Our method combines three point trackers and uses image evidence when their predictions disagree.

## Method

1. Run CoTracker3, RoboTracker and RoboTracker-Warp from the same query point.
2. Give nearby predictions more support, weighted by each tracker's confidence.
3. When predictions disagree, compare each candidate with the query using DINOv2 features. When a SAM mask is available, candidates inside the object gain weight and candidates outside lose weight.
4. Pick the candidate with the most support and average nearby predictions. Use the same image evidence to weight the visibility estimate.

[Flowchart](figures/consensus-pipeline.png) · [Consensus code](cs302_trajectory_consensus.py) · [DINOv2 and SAM code](cs302_appearance_consensus.py)

## Results

### Final comparison

We selected the weights on 13 pilot clips and evaluated all methods on the same 20 RoboTrack-Bench clips. The models use frozen pretrained weights. AJ measures localization and visibility together.

| Method | AJ ↑ | Visibility accuracy ↑ |
| --- | ---: | ---: |
| PIPs | 41.476 | 74.373% |
| CoTracker3 | 63.536 | 89.011% |
| RoboTracker | 65.318 | 88.717% |
| RoboTracker-Warp | 67.206 | 90.905% |
| Spatial consensus | 69.049 | 91.380% |
| **Spatial consensus + DINOv2 and SAM** | **69.244** | **91.504%** |

The final method gains 5.708 AJ points over CoTracker3 and 2.038 over RoboTracker-Warp. Adding image evidence to spatial consensus contributes 0.195 AJ points. It uses three tracker passes and the DINOv2 and SAM models.

[Per-video results](results/appearance-consensus-check.json) · [Confidence comparison](figures/confidence-evidence.png) · [Metric curves](figures/tolerance-curves.png) · [Experiment details](docs/experiments.md)

## Quick CPU replay

The repository includes predictions, image scores and annotations for all 33 clips. The CPU replay uses these files to recalculate the pilot settings and evaluation table.

### Environment setup

Use Python 3.12 on Linux. Run from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
mkdir -p vendor
git clone https://github.com/allenai/robotrack.git vendor/robotrack
git -C vendor/robotrack checkout a731bd9f1fe4fe742929cf14c7b58300c19899c3
python -m pip install -e vendor/robotrack
bash scripts/replay.sh
```

The final scores are written to `runs/replay/appearance-consensus-check.json`. PIPs scores are in `runs/replay/pips.json`.

[Reproduce from video](docs/reproduction.md) · [Data and attribution](data/README.md)
