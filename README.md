# Confidence-weighted Tracker Consensus on RoboTrack-Bench

**CS302 course project · Xintong Zhang and Yunzhen Zhang**

Our offline method tracks the same query with CoTracker3, RoboTracker and RoboTracker-Warp. When the tracks disagree, DINOv2 checks their appearance against the query and SAM supplies object-region evidence. The method uses these cues to weight the spatial votes and pooled visibility confidence.

**69.244 AJ** on 20 RoboTrack-Bench videos, **+5.708 points over CoTracker3**, **+2.038 over RoboTracker-Warp**, and **+0.195 over spatial consensus alone**.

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
| Three-tracker spatial consensus | 69.049 | 81.417 | 91.380 | 70.476 |
| **Consensus with DINOv2 and SAM** | **69.244** | 81.468 | 91.504 | 70.476 |

Image evidence raises visibility accuracy from 91.380% to 91.504%. It improves AJ on six videos, ties on 12 and declines on two. The method uses three tracker passes plus DINOv2 features and SAM object regions. [Image-evidence results](results/appearance-consensus-check.json) · [Consensus and single-tracker scores](results/consensus-check.json) · [PIPs scores](results/pips-check.json)

### Confidence evidence

![AJ and visibility accuracy changes when using appearance and masks](figures/confidence-evidence.png)

[Evidence controls and rank diagnostic](docs/experiments.md#image-evidence-for-tracker-confidence)

### Metric curves

The top panels show Jaccard and position accuracy at each pixel tolerance. The lower panels show the change against CoTracker3.

![Pixel-tolerance curves for CoTracker3 and consensus with image evidence](figures/tolerance-curves.png)

![AJ changes against CoTracker3 across the 20 videos](figures/paired-aj.png)

| Figure | PNG for slides | Editable SVG | Underlying values |
| --- | --- | --- | --- |
| Algorithm overview | [PNG](figures/consensus-pipeline.png) | [SVG](figures/consensus-pipeline.svg) | [Implementation](cs302_appearance_consensus.py) |
| Confidence evidence | [PNG](figures/confidence-evidence.png) | [SVG](figures/confidence-evidence.svg) | [CSV](data/plot-data/confidence-evidence.csv) |
| Pixel-tolerance curves | [PNG](figures/tolerance-curves.png) | [SVG](figures/tolerance-curves.svg) | [CSV](data/plot-data/tolerance-curves.csv) |
| Per-video AJ changes | [PNG](figures/paired-aj.png) | [SVG](figures/paired-aj.svg) | [CSV](data/plot-data/paired-aj.csv) |

Regenerate the figures and CSVs with `python scripts/make_figures.py`. The earlier SAM/DINOv2 recovery and position-refinement experiments are in the [experiment appendix](docs/experiments.md#position-refinement-on-the-final-20-video-split).

## Method

1. **Track the same query.** Run three frozen trackers and transform their predictions into the same coordinate system.
2. **Check image evidence on disagreements.** Compare the DINOv2 feature at each predicted position to the query feature. Sample the SAM region near the prediction when a valid mask is available.
3. **Reweight and fuse.** Use relative appearance similarity and region support to adjust each tracker’s vote. Select the location with strongest spatial support, average neighboring coordinates and pool visibility confidence with the same image-evidence weights.

The spatial rule uses a scale of two normalized pixels and priors of 4:2:1 for RoboTracker-Warp, RoboTracker and CoTracker3. The image rule activates when any pair of tracks is at least eight normalized pixels apart. Both rules were selected on the 13 pilot clips. [Spatial grid](results/consensus-calibration.json) · [Image-evidence grid](results/appearance-consensus-calibration.json)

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

The repository includes numerical predictions, image-evidence scores and annotations for the 13 pilot and 20 evaluation clips. The replay selects the spatial and image-evidence rules and scores them without downloading videos or model weights.

```bash
bash scripts/replay.sh
```

The main outputs are `runs/replay/appearance-consensus-check.json` and `runs/replay/appearance-consensus-diagnostics.json`. The spatial control is in `runs/replay/consensus-check.json`. The script also reproduces the earlier recovery reports. [Replay formats and attribution](data/README.md)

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

### Generate DINOv2 and SAM evidence

From the main environment, download the frozen image models, then prepare sampled SAM regions from the existing CoTracker3 predictions. The feature extractor evaluates the three tracks at the same query and frame indices.

```bash
git clone https://github.com/facebookresearch/sam2.git vendor/sam2
git -C vendor/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
hf download facebook/dinov2-small config.json model.safetensors \
  --revision ed25f3a31f01632728cabb09d1542f84ab7b0056 --local-dir models/dinov2-small
hf download facebook/sam2.1-hiera-tiny sam2.1_hiera_tiny.pt \
  --revision de431c4043854a71d8101e17995dfe596bf101a5 --local-dir models/sam2

printf '%s\n' "${clip_ids[@]}" > "$RUN/clip-ids.txt"
python cs302_robotrack.py prepare --data-root "$DATA" --cache "$RUN/base" \
  --clips "$RUN/clip-ids.txt" --base-predictions "$PRED/pred_cotracker3_online" \
  --dino models/dinov2-small
python cs302_multi_recovery.py prepare-masks --input "$RUN/base" --clips "$RUN/clip-ids.txt" \
  --data-root "$DATA" --mask-cache "$RUN/masks" --sam-repo vendor/sam2 \
  --sam-checkpoint models/sam2/sam2.1_hiera_tiny.pt
python cs302_appearance_consensus.py prepare --cache "$RUN/cache" --clips "$RUN/clip-ids.txt" \
  --data-root "$DATA" --dino models/dinov2-small --masks "$RUN/masks" --output "$RUN/appearance"

python cs302_appearance_consensus.py calibrate --cache "$RUN/cache" --evidence "$RUN/appearance" \
  --clips data/splits/recovery-pilot-clips.txt --spatial-config "$RUN/config.json" \
  --config "$RUN/appearance-config.json"
python cs302_appearance_consensus.py score --cache "$RUN/cache" --evidence "$RUN/appearance" \
  --clips data/splits/recovery-check-clips.txt --spatial-config "$RUN/config.json" \
  --config "$RUN/appearance-config.json" --out "$RUN/appearance-check.json" \
  --diagnostics "$RUN/appearance-diagnostics.json"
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

The trackers and image encoders remain frozen. The nine-setting spatial grid is followed by calibration of the image weights and disagreement rule on the same 13 pilot clips. Evaluation uses 20 clips distinct from the pilot. The experiment appendix documents the evaluation rule and the earlier learned heads, including their synthetic training data and commands. [Calibration grid](results/consensus-calibration.json) · [Experiment protocols](docs/experiments.md#main-consensus-evaluation-protocol)

## Data and source attribution

RoboTrack-Bench and RoboTrack-15M were released by Ai2. This repository includes processed annotation arrays and numerical predictions. The download scripts fetch the original videos and pretrained models from their sources. [Data formats, model references and licenses](data/README.md)
