# Point Recovery After Occlusion on RoboTrack-Bench

**CS302 course project · Xintong Zhang and Yunzhen Zhang**

Given a video and a query pixel, our offline tracker recovers its position after gaps in a CoTracker3 trajectory. SAM 2.1 restricts DINOv2's candidate search. CoTracker3 tracks each candidate backward to verify its identity, then uses agreement on later frames to confirm recovery. A second CoTracker3 pass refines visible positions where its trajectory agrees with the original track.

On the same 20 RoboTrack-Bench videos, the combined method scores **64.063 AJ**, compared with **63.536** for CoTracker3 and **41.476** for PIPs.

[Results and presentation figures](#results-and-presentation-figures) · [CPU replay](#quick-cpu-replay) · [GPU reproduction](#full-gpu-reproduction-from-video) · [Training and calibration](#training-and-calibration) · [Data and attribution](data/README.md)

![Point tracking, recovery and position refinement](figures/algorithm.png)

## Results and presentation figures

### Final comparison

All methods use the same 20 RoboTrack-Bench videos, query points and evaluation metrics. AJ measures position and visibility together. δ avg averages position accuracy at 1, 2, 4, 8 and 16 pixels after scaling the frame to 256 × 256. OA measures visibility classification accuracy. The reappearance column averages position accuracy on the first visible frame following an annotated occlusion.

| Method | AJ ↑ | δ avg ↑ | OA ↑ | Reappearance δ avg ↑ |
| --- | ---: | ---: | ---: | ---: |
| PIPs | 41.476 | 61.831 | 74.373 | 38.571 |
| CoTracker3 | 63.536 | 77.737 | 89.011 | 59.286 |
| **CoTracker3 + recovery and position refinement** | **64.063** | 78.236 | 89.040 | 60.476 |

The combined method adds **0.527 AJ points** and **1.190 reappearance δ avg points** over CoTracker3. AJ improves on 16 videos and declines on four. The method runs an additional offline CoTracker3 pass. [PIPs scores by video](results/pips-check.json) · [CoTracker3 and combined-method scores by video](results/refined-recovery-check.json) · [Recovery ablations](docs/experiments.md#recovery-ablations)

### Metric curves

The top panels show Jaccard and position accuracy at each pixel tolerance. The lower panels show the change against CoTracker3.

![Jaccard and position accuracy by pixel tolerance with changes against CoTracker3](figures/tolerance-curves.png)

![Paired changes in Average Jaccard by video](figures/paired-aj.png)

### Candidate search analysis

SAM supplied usable regions for 2,098 of 3,232 sampled point-frames. Those regions used **10.8%** of the DINOv2 grid on average and contained **668 of 690** annotated visible points. In the 93 intervals with a visible sampled target, 53 pools contained a point within four pixels and the reverse ranker selected such a point in 35. SAM changed 38 of 185 pools and seven selected seeds. [Coverage and ranking data](results/candidate-diagnostics.json)

![Recovery interval counts with a visible target, a correct candidate and a correct selected point](figures/candidate-diagnostics.png)

| Figure | PNG for slides | Editable SVG | Underlying values |
| --- | --- | --- | --- |
| Algorithm overview | [PNG](figures/algorithm.png) | [SVG](figures/algorithm.svg) | [Implementation](cs302_refined_recovery.py) |
| Pixel-tolerance curves | [PNG](figures/tolerance-curves.png) | [SVG](figures/tolerance-curves.svg) | [CSV](data/plot-data/tolerance-curves.csv) |
| Per-video AJ changes | [PNG](figures/paired-aj.png) | [SVG](figures/paired-aj.svg) | [CSV](data/plot-data/paired-aj.csv) |
| Candidate diagnostics | [PNG](figures/candidate-diagnostics.png) | [SVG](figures/candidate-diagnostics.svg) | [JSON](results/candidate-diagnostics.json) |

Regenerate the figures and CSVs with `python scripts/make_figures.py`. The larger PIPs, learned-fusion and external-tracker comparisons use the larger 265-clip public split. Their results and reproduction notes are in the [experiment appendix](docs/experiments.md).

## Algorithm

1. **Find a lost interval.** CoTracker3 predicts coordinates and confidence from the original query. A run of low-confidence frames triggers the candidate search.
2. **Propose within SAM regions.** Prompt SAM 2.1 with the original query. Match intermediate and final DINOv2 features against the query and up to two confident pre-gap positions. Select up to four separated space-time peaks, with one full-image option available when masks drift or are missing.
3. **Verify backward and retrack forward.** Reverse CoTracker3 predictions check each candidate against trusted references. A finite-difference update uses two nearby probes to refine the candidate when its reverse check improves. CoTracker3 then propagates the selected point forward. The final variant also uses up to 16 frames from the verified backward path.
4. **Accept a recovery.** A candidate with nearby SAM support, sufficient confidence and low reverse cost needs at least two confirmations within the next 32 frames. On a confirmation frame, the high-confidence original track and recovered track must agree within two normalized pixels. The accepted proposal supplies coordinates and visibility for a previously missing frame.
5. **Refine visible positions.** Run the offline CoTracker3 checkpoint on the same query. When both trajectories see the point and agree within four normalized pixels, use 60% of the original position and 40% of the offline position.

All model checkpoints stay frozen. The code is organized into [candidate generation](cs302_multi_recovery.py), [recovery verification](cs302_verified_recovery.py), and [position refinement](cs302_refined_recovery.py).

## Environment setup

The recorded GPU runs used Linux, Python 3.12, an NVIDIA A100, PyTorch 2.5.1 with CUDA 12.4 and torchvision 0.20.1. The numeric replay runs on CPU. Start at the root of the cloned project.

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

The repository includes processed RoboTrack annotations, CoTracker3 trajectories, proposal trajectories and SAM masks for all 33 project clips, plus offline CoTracker3 and PIPs tracks for the 20 evaluation clips. This replay requires the environment above and evaluates the saved numerical predictions without fetching videos or checkpoints.

```bash
bash scripts/replay.sh
```

The script selects the recovery rule on the 13 pilot clips and evaluates it on the fixed 20-clip list. The main comparison is reproduced in `runs/replay/refined-check.json` and `runs/replay/pips.json`. The calibration and earlier recovery-only comparison are written to `runs/replay/calibration.json` and `runs/replay/check.json`. Regenerate the mask and proposal statistics with `python scripts/recovery_diagnostics.py`. [Replay input formats and license notices](data/README.md)

## Full GPU reproduction from video

### Download the input data and models

The default download retrieves only the 13 pilot and 20 evaluation clips from the pinned RoboTrack-Bench revision. Add `--public` to fetch the larger public-video split used in the appendix.

```bash
python scripts/download_benchmark.py
git clone https://github.com/facebookresearch/co-tracker.git vendor/co-tracker
git -C vendor/co-tracker checkout 26573edde8e6da9104b931cee39db6af8bf81a06
git clone https://github.com/facebookresearch/sam2.git vendor/sam2
git -C vendor/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4

hf download facebook/dinov2-small config.json model.safetensors \
  --revision ed25f3a31f01632728cabb09d1542f84ab7b0056 --local-dir models/dinov2-small
hf download facebook/sam2.1-hiera-tiny sam2.1_hiera_tiny.pt \
  --revision de431c4043854a71d8101e17995dfe596bf101a5 --local-dir models/sam2
```

The CoTracker3 hub loader retrieves the released `scaled_online.pth` and `scaled_offline.pth` checkpoints when each is first used. The SAM wrapper imports the pinned checkout through `--sam-repo` and runs with optional mask postprocessing disabled, so the extra CUDA extension is unnecessary.

### Process videos and generate candidates

The benchmark loader decodes each clip, resizes video and point coordinates to 384 × 512, and uses the first labeled visible frame as each point's query. Coordinates and visibility annotations after the query are used to score predictions.

```bash
DATA=inputs/RoboTrack-Bench
DINO=models/dinov2-small
SAM=models/sam2/sam2.1_hiera_tiny.pt
RUN=runs/full

for split in pilot check; do
  ids="data/splits/recovery-$split-clips.txt"
  python cs302_robotrack.py prepare --data-root "$DATA" --clips "$ids" \
    --cotracker-repo vendor/co-tracker --dino "$DINO" --cache "$RUN/baseline"
  python cs302_multi_recovery.py prepare-masks --input "$RUN/baseline" --clips "$ids" \
    --data-root "$DATA" --mask-cache "$RUN/masks" --sam-repo vendor/sam2 \
    --sam-checkpoint "$SAM"
  python cs302_multi_recovery.py prepare-candidates --input "$RUN/baseline" --clips "$ids" \
    --data-root "$DATA" --mask-cache "$RUN/masks" --cache "$RUN/candidates" \
    --cotracker-repo vendor/co-tracker --dino "$DINO"
done
```

The stages cache their results by clip and skip completed items on a rerun. Use a fresh output directory when changing the checkpoints, inputs or candidate settings. Reduce `--batch-size` for candidate tracking if GPU memory is limited. GPU kernels may introduce small numerical differences. The CPU replay uses the exact archived inputs for the published scores.

### Calibrate and evaluate

```bash
python cs302_verified_recovery.py calibrate --input "$RUN/baseline" \
  --clips data/splits/recovery-pilot-clips.txt --candidates "$RUN/candidates" \
  --masks "$RUN/masks" --config "$RUN/verified-calibration.json"

python cs302_refined_recovery.py prepare-offline --input "$RUN/baseline" \
  --clips data/splits/recovery-check-clips.txt --data-root "$DATA" \
  --cotracker-repo vendor/co-tracker --cache "$RUN/offline"

python cs302_refined_recovery.py score --input "$RUN/baseline" \
  --clips data/splits/recovery-check-clips.txt --candidates "$RUN/candidates" \
  --masks "$RUN/masks" --config "$RUN/verified-calibration.json" \
  --offline "$RUN/offline" --out "$RUN/refined-check.json"
```

### Reproduce the PIPs baseline

```bash
git clone https://github.com/aharley/pips.git vendor/pips
git -C vendor/pips checkout a05a120bd3896eeb1ab28346c00e78543ff83df5
hf download aharley/pips model-000200000.pth --local-dir models/pips

python cs302_pips.py --repo vendor/pips --checkpoint models/pips/model-000200000.pth \
  --data-root "$DATA" --clips data/splits/recovery-check-clips.txt --out "$RUN/pips"
python -m scripts.score_pips --input "$RUN/baseline" --predictions "$RUN/pips" \
  --clips data/splits/recovery-check-clips.txt --out "$RUN/pips.json"
```

## Training and calibration

The final pipeline uses frozen pretrained models. Its fitting step is a small grid search over the reverse-check cost, number of confirmations and confirmation horizon on the 13 pilot videos. The resulting settings are fixed for the 20-video evaluation. This was the comparison split used throughout the iterative project. [Calibration grid](results/verified-recovery-calibration.json) · [Simulation validation](results/simulation-validation.json)

The earlier trainable comparisons fit only a position fusion head, a visibility head, a temporal gate or a DINOv2 feature adapter. The [experiment appendix](docs/experiments.md) gives the RoboTrack-15M subset command, training commands and baseline evaluation instructions.

## Data and source attribution

RoboTrack-Bench and RoboTrack-15M were released by Ai2. The packaged replay includes resized annotation arrays and our numerical predictions. Download commands fetch the upstream videos and pretrained checkpoints under their original terms. [Data format, source revisions and attribution](data/README.md)

The baseline implementations use [PIPs](https://github.com/aharley/pips) and [CoTracker3](https://github.com/facebookresearch/co-tracker). The recovery pipeline also uses [DINOv2](https://github.com/facebookresearch/dinov2), [SAM 2](https://github.com/facebookresearch/sam2), and the [RoboTrack evaluation code](https://github.com/allenai/robotrack).
