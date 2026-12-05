# Multi-tracker Consensus on RoboTrack-Bench

**CS302 course project · Xintong Zhang and Yunzhen Zhang**

Our offline method tracks the same query with CoTracker3, RoboTracker and RoboTracker-Warp. At each frame, it picks the location with the strongest confidence-weighted spatial support and averages the predictions near that location.

**69.049 AJ** on 20 RoboTrack-Bench videos, **+5.513 points over CoTracker3** and **+1.843 over RoboTracker-Warp**, the strongest single model in the comparison.

[Results and presentation figures](#results-and-presentation-figures) · [CPU replay](#quick-cpu-replay) · [GPU reproduction](#full-gpu-reproduction-from-video) · [Experiment appendix](docs/experiments.md) · [Data and attribution](data/README.md)

![Three-tracker consensus from shared point queries to a single trajectory](figures/consensus-pipeline.png)

## Results and presentation figures

### Final comparison

All rows use the same 20 RoboTrack-Bench videos, query frames and annotation set. AJ measures position and visibility together. δ avg averages position accuracy at 1, 2, 4, 8 and 16 pixels on 256 × 256 coordinates. OA measures visibility classification accuracy. Reappearance δ avg is measured on the first visible frame after an annotated occlusion.

| Method | AJ ↑ | δ avg ↑ | OA ↑ | Reappearance δ avg ↑ |
| --- | ---: | ---: | ---: | ---: |
| PIPs | 41.476 | 61.831 | 74.373 | 38.571 |
| CoTracker3 | 63.536 | 77.737 | 89.011 | 59.286 |
| RoboTracker | 65.318 | 79.142 | 88.717 | 61.905 |
| RoboTracker-Warp | 67.206 | 78.779 | 90.905 | 69.762 |
| **Three-tracker consensus** | **69.049** | 81.417 | 91.380 | 70.476 |

The three-tracker method uses three inference passes, including the more expensive dense Warp model. The individual baselines and the combined method are scored on the same queries. [Consensus and single-tracker scores by video](results/consensus-check.json) · [PIPs scores by video](results/pips-check.json)

### Metric curves

The top panels show Jaccard and position accuracy at each pixel tolerance. The lower panels show the change against CoTracker3.

![Pixel-tolerance curves for CoTracker3 and the three-tracker consensus](figures/tolerance-curves.png)

![AJ changes against CoTracker3 across the 20 videos](figures/paired-aj.png)

| Figure | PNG for slides | Editable SVG | Underlying values |
| --- | --- | --- | --- |
| Algorithm overview | [PNG](figures/consensus-pipeline.png) | [SVG](figures/consensus-pipeline.svg) | [Implementation](cs302_trajectory_consensus.py) |
| Pixel-tolerance curves | [PNG](figures/tolerance-curves.png) | [SVG](figures/tolerance-curves.svg) | [CSV](data/plot-data/tolerance-curves.csv) |
| Per-video AJ changes | [PNG](figures/paired-aj.png) | [SVG](figures/paired-aj.svg) | [CSV](data/plot-data/paired-aj.csv) |

Regenerate the figures and CSVs with `python scripts/make_figures.py`. The earlier SAM/DINOv2 recovery and position-refinement experiments are in the [experiment appendix](docs/experiments.md#position-refinement-on-the-final-20-video-split).

## Method

1. **Track the same query.** Run the three frozen trackers and transform all predictions to the benchmark coordinate system.
2. **Measure spatial support.** Treat each prediction as a candidate. Weight its neighboring predictions by model confidence and distance from the candidate.
3. **Pick a consensus location.** Select the candidate with the highest support and average nearby coordinates with the same spatial weights. Pool the trackers' visibility confidences separately.

The pilot selects a spatial scale of two normalized pixels and model priors of 4:2:1 in the order RoboTracker-Warp, RoboTracker and CoTracker3. The selected rule is fixed before scoring the 20 evaluation clips. [Pilot grid](results/consensus-calibration.json)

## Environment setup

The numeric replay runs on CPU. We used Linux and Python 3.12. The CoTracker3 and RoboTracker GPU environment uses PyTorch 2.5.1 with CUDA 12.4 and torchvision 0.20.1. RoboTracker-Warp uses a separate environment described below. Start at the root of the cloned project.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install PyTorch for your device. For the CUDA 12.4 run use the first command. For replay on a CPU use the second.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
```

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

Then install the remaining packages and the pinned benchmark evaluator.

```bash
python -m pip install -r requirements.txt
mkdir -p vendor
git clone https://github.com/allenai/robotrack.git vendor/robotrack
git -C vendor/robotrack checkout a731bd9f1fe4fe742929cf14c7b58300c19899c3
python -m pip install -e vendor/robotrack
```

## Quick CPU replay

The repository includes numerical predictions and annotations for the 13 pilot and 20 evaluation clips. The replay selects the consensus rule and scores it without downloading videos or model weights.

```bash
bash scripts/replay.sh
```

The main outputs are `runs/replay/consensus-calibration.json`, `runs/replay/consensus-check.json` and `runs/replay/pips.json`. The script also reproduces the earlier recovery reports. [Replay formats and attribution](data/README.md)

## Full GPU reproduction from video

Download the 33 benchmark videos and set up the tracker code from the repository root. The second environment isolates the Warp model's requirements.

```bash
python scripts/download_benchmark.py
git clone https://github.com/facebookresearch/co-tracker.git vendor/co-tracker
git -C vendor/co-tracker checkout 26573edde8e6da9104b931cee39db6af8bf81a06
git clone https://github.com/facebookresearch/cowtracker.git vendor/cowtracker
git -C vendor/cowtracker checkout 1454f20045d3b514e5b8417907152677f3dba621
git -C vendor/cowtracker submodule update --init --recursive
conda env create -f vendor/cowtracker/environments.yml
conda run -n cowtracker python -m pip install -e "$PWD/vendor/robotrack[warp]"

hf download allenai/RoboTracker robotracker.pth \
  --revision 21c9763f776bbaaf25d94c10a2b2e52748af0b8f --local-dir models/robotracker
hf download allenai/RoboTracker-Warp robotracker_warp.pth \
  --revision 8b633850657078bd2c2db527b68ce317d18b3f19 --local-dir models/robotracker-warp
```

RoboTracker-Warp uses the official CoWTracker stack and noncommercial weights. Its upstream evaluation needs approximately 47 GB of GPU memory. [Upstream Warp prerequisites](https://github.com/allenai/robotrack/blob/a731bd9f1fe4fe742929cf14c7b58300c19899c3/README.md#robotracker-warp-and-cowtracker)

### Export predictions and score the consensus

The evaluators query each point on its first labeled visible frame and export trajectories in source-image coordinates. The preparation step converts the predictions and annotations to 256 × 256 evaluation coordinates.

```bash
DATA=inputs/RoboTrack-Bench
RUN=runs/consensus
PRED="$RUN/predictions"
mapfile -t clip_ids < <(cat data/splits/recovery-{pilot,check}-clips.txt)

python scripts/export_cotracker_baseline.py --repo vendor/co-tracker --mode online \
  --data-root "$DATA" --clips "${clip_ids[@]}" --save-predictions "$PRED/pred_cotracker3_online" \
  --out "$RUN/cotracker3.json"
python -m robotrack.eval_alltracker --checkpoint models/robotracker/robotracker.pth \
  --data-root "$DATA" --clips "${clip_ids[@]}" --save-predictions "$PRED/pred_robotracker" \
  --out "$RUN/robotracker.json"
conda run -n cowtracker --no-capture-output python -m robotrack.eval_cowtracker \
  --cowtracker-repo vendor/cowtracker --checkpoint models/robotracker-warp/robotracker_warp.pth \
  --data-root "$DATA" --clips "${clip_ids[@]}" --save-predictions "$PRED/pred_robotracker-warp" \
  --out "$RUN/robotracker-warp.json"

python cs302_consensus.py prepare --preset three --predictions "$PRED" \
  --data-root "$DATA" --cache "$RUN/cache"
python cs302_trajectory_consensus.py calibrate --cache "$RUN/cache" \
  --clips data/splits/recovery-pilot-clips.txt --config "$RUN/config.json"
python cs302_trajectory_consensus.py score --cache "$RUN/cache" \
  --clips data/splits/recovery-check-clips.txt --config "$RUN/config.json" --out "$RUN/check.json"
```

### Reproduce the PIPs baseline

```bash
git clone https://github.com/aharley/pips.git vendor/pips
git -C vendor/pips checkout a05a120bd3896eeb1ab28346c00e78543ff83df5
hf download aharley/pips model-000200000.pth --local-dir models/pips

python cs302_pips.py --repo vendor/pips --checkpoint models/pips/model-000200000.pth \
  --data-root "$DATA" --clips data/splits/recovery-check-clips.txt --out "$RUN/pips"
python -m scripts.score_pips --input data/replay/baseline --predictions "$RUN/pips" \
  --clips data/splits/recovery-check-clips.txt --out "$RUN/pips.json"
```

## Training and calibration

All three pretrained trackers remain frozen. Calibration runs a nine-setting grid on the 13 pilot clips. Evaluation uses 20 clips distinct from the pilot. The experiment appendix documents the evaluation rule and the earlier learned heads, including their synthetic training data and commands. [Calibration grid](results/consensus-calibration.json) · [Experiment protocols](docs/experiments.md#main-consensus-evaluation-protocol)

## Data and source attribution

RoboTrack-Bench and RoboTrack-15M were released by Ai2. This repository includes processed annotation arrays and numerical predictions. The download scripts fetch the original videos and pretrained models from their sources. [Data formats, model references and licenses](data/README.md)
