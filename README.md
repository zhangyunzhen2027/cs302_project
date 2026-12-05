# Point Recovery After Occlusion on RoboTrack-Bench

**CS302 course project · Xintong Zhang and Yunzhen Zhang**

Given a video and a query pixel, our offline tracker recovers its position after gaps in a CoTracker3 trajectory. SAM 2.1 restricts DINOv2's candidate search. CoTracker3 tracks each candidate backward to verify its identity, then uses agreement on later frames to decide whether to mark a recovered point visible.

**64.840 AJ** on the 20-video evaluation split, up **1.304 points** over CoTracker3 at its original threshold and **0.039 points** over CoTracker3 at the matched 0.75 threshold.

[Results and presentation figures](#results-and-presentation-figures) · [CPU replay](#quick-cpu-replay) · [GPU reproduction](#full-gpu-reproduction-from-video) · [Training and calibration](#training-and-calibration) · [Data and attribution](data/README.md)

![Five-step algorithm from detecting a lost point to later-frame verification](figures/algorithm.png)

## Results and presentation figures

### Final comparison

All rows use the same 20 RoboTrack-Bench videos. AJ measures position and visibility together. δ avg averages position accuracy at 1, 2, 4, 8 and 16 pixels after scaling the frame to 256 × 256. OA measures visibility classification accuracy. The reappearance column averages position accuracy on the first visible frame following an annotated occlusion.

| Method | AJ ↑ | δ avg ↑ | OA ↑ | Reappearance δ avg ↑ |
| --- | ---: | ---: | ---: | ---: |
| CoTracker3, original threshold 0.60 | 63.536 | 77.737 | 89.011 | 59.286 |
| CoTracker3, threshold 0.75 | 64.801 | 77.737 | 89.476 | 59.286 |
| Previous selective recovery, threshold 0.75 | 64.787 | 77.814 | 89.451 | 59.762 |
| Recovery with the later-frame confirmation removed, threshold 0.75 | 64.747 | 77.809 | 89.392 | 60.000 |
| **Final verified recovery, threshold 0.75** | **64.840** | 77.754 | 89.511 | 59.762 |

At the matched threshold, 4 clips improve, 13 tie and 3 decline. The final rule adds 88 visible predictions. Of those, 49 are visible in the annotations and 48 fall within four pixels of the annotated target. The 0.75 threshold accounts for most of the total AJ gain. Later-frame confirmation improves AJ by 0.093 points relative to the same recovery pipeline with that check removed. [Final per-video scores](results/verified-recovery-check.json)

### Recovery ablations

| Variant on the 20 clips | AJ ↑ |
| --- | ---: |
| DINOv2 single-candidate re-tracking with reverse refinement | 61.882 |
| Single-candidate re-tracking with SAM visibility confirmation | 62.817 |
| SAM confirmation plus a veto for uncertain baseline predictions | 63.006 |
| Full-image multi-candidate search with reverse ranking | 61.148 |
| SAM-constrained multi-candidate search with reverse ranking | 61.173 |
| SAM-constrained search and backward fill | 60.630 |
| SAM-constrained search and single-candidate fallback | 61.101 |
| SAM-constrained search with pilot-calibrated acceptance | 63.025 |
| Previous SAM recovery acceptance at threshold 0.75 | 64.256 |
| Selective recovery at threshold 0.75 | 64.787 |
| Verified recovery at threshold 0.75 | **64.840** |

Earlier variants use their recorded visibility policies. The final comparison above includes a controlled ablation at the fixed threshold. [Single-candidate report](results/recovery-check.json) · [SAM visibility report](results/sam-recovery-check.json) · [Multi-candidate report](results/multi-recovery-check.json) · [Selective recovery report](results/selective-recovery-check.json)

![AJ ablation chart on the 20 evaluation videos](figures/aj-ablation.png)

### Metric curves

The top panels show Jaccard and position accuracy at each pixel tolerance. The lower panels show the change against CoTracker3 with the same threshold.

![Jaccard and position accuracy by pixel tolerance with matched-threshold deltas](figures/tolerance-curves.png)

![Paired changes in Average Jaccard by video](figures/paired-aj.png)

### Candidate search analysis

SAM supplied usable regions for 2,098 of 3,232 sampled point-frames. Those regions used **10.8%** of the DINOv2 grid on average and contained **668 of 690** annotated visible points. In the 93 intervals with a visible sampled target, 53 pools contained a point within four pixels and the reverse ranker selected such a point in 35. SAM changed 38 of 185 pools and seven selected seeds. [Coverage and ranking data](results/candidate-diagnostics.json)

![Recovery interval counts with a visible target, a correct candidate and a correct selected point](figures/candidate-diagnostics.png)

| Figure | PNG for slides | Editable SVG | Underlying values |
| --- | --- | --- | --- |
| Algorithm overview | [PNG](figures/algorithm.png) | [SVG](figures/algorithm.svg) | [Implementation](cs302_multi_recovery.py) |
| AJ ablations | [PNG](figures/aj-ablation.png) | [SVG](figures/aj-ablation.svg) | [CSV](data/plot-data/aj-ablation.csv) |
| Pixel-tolerance curves | [PNG](figures/tolerance-curves.png) | [SVG](figures/tolerance-curves.svg) | [CSV](data/plot-data/tolerance-curves.csv) |
| Per-video AJ changes | [PNG](figures/paired-aj.png) | [SVG](figures/paired-aj.svg) | [CSV](data/plot-data/paired-aj.csv) |
| Candidate diagnostics | [PNG](figures/candidate-diagnostics.png) | [SVG](figures/candidate-diagnostics.svg) | [JSON](results/candidate-diagnostics.json) |

Regenerate the figures and CSVs with `python scripts/make_figures.py`. Earlier PIPs, learned-fusion and external-tracker comparisons use the larger 265-clip public split. Their results and reproduction notes are in the [experiment appendix](docs/experiments.md).

## Algorithm

1. **Find a lost interval.** CoTracker3 predicts coordinates and confidence from the original query. At least three consecutive frames under 0.60 trigger the candidate search. The scored baseline visibility threshold is 0.75.
2. **Propose within SAM regions.** Prompt SAM 2.1 with the original query. Match intermediate and final DINOv2 features against the query and up to two confident pre-gap positions. Select up to four separated space-time peaks, with one full-image option available when masks drift or are missing.
3. **Verify backward and retrack forward.** Reverse CoTracker3 predictions check each candidate against trusted references. A finite-difference update uses two nearby probes to refine the candidate when its reverse check improves. CoTracker3 then propagates the selected point forward. The final variant also uses up to 16 frames from the verified backward path.
4. **Accept a recovery.** A candidate with nearby SAM support, sufficient confidence and low reverse cost needs at least two confirmations within the next 32 frames. On a confirmation frame, the high-confidence original track and recovered track must agree within two normalized pixels. The accepted proposal supplies coordinates and visibility for a previously missing frame.

The three model checkpoints stay frozen. Proposal generation is in [cs302_multi_recovery.py](cs302_multi_recovery.py) and the final rule is in [cs302_verified_recovery.py](cs302_verified_recovery.py).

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

The repository includes processed RoboTrack annotations, CoTracker3 trajectories, proposal trajectories and SAM masks for all 33 project clips. This replay requires the environment above and evaluates the saved numerical predictions without fetching videos or checkpoints.

```bash
bash scripts/replay.sh
```

The script selects the recovery rule on the 13 pilot clips and evaluates it on the fixed 20-clip list. It writes `runs/replay/calibration.json` and `runs/replay/check.json`. The matched baseline and final scores are approximately **64.801** and **64.840 AJ**. Regenerate the mask and proposal statistics with `python scripts/recovery_diagnostics.py`. [Replay input formats and license notices](data/README.md)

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

The CoTracker3 hub loader retrieves the released `scaled_online.pth` checkpoint on the first run. The SAM wrapper imports the pinned checkout through `--sam-repo` and runs with optional mask postprocessing disabled, so the extra CUDA extension is unnecessary.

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
python cs302_selective_recovery.py calibrate --input "$RUN/baseline" \
  --clips data/splits/recovery-pilot-clips.txt --candidates "$RUN/candidates" \
  --masks "$RUN/masks" --config "$RUN/selective-calibration.json"

python cs302_verified_recovery.py calibrate --input "$RUN/baseline" \
  --clips data/splits/recovery-pilot-clips.txt --candidates "$RUN/candidates" \
  --masks "$RUN/masks" --config "$RUN/verified-calibration.json"

python cs302_verified_recovery.py score --input "$RUN/baseline" \
  --clips data/splits/recovery-check-clips.txt --candidates "$RUN/candidates" \
  --masks "$RUN/masks" --config "$RUN/verified-calibration.json" \
  --selective-config "$RUN/selective-calibration.json" --out "$RUN/check.json"
```

## Training and calibration

The final pipeline uses frozen pretrained models. Its fitting step is a small grid search over the reverse-check cost, number of confirmations and confirmation horizon on the 13 pilot videos. The resulting settings are fixed for the 20-video evaluation. This was the comparison split used throughout the iterative project. The 0.75 threshold came from the earlier eight-video simulation validation. [Calibration grid](results/verified-recovery-calibration.json) · [Simulation validation](results/simulation-validation.json)

The earlier trainable comparisons fit only a position fusion head, a visibility head, a temporal gate or a DINOv2 feature adapter. The [experiment appendix](docs/experiments.md) gives the RoboTrack-15M subset command, training commands and baseline evaluation instructions.

## Data and source attribution

RoboTrack-Bench and RoboTrack-15M were released by Ai2. The packaged replay includes resized annotation arrays and our numerical predictions. Download commands fetch the upstream videos and pretrained checkpoints under their original terms. [Data format, source revisions and attribution](data/README.md)

The tracker uses [CoTracker3](https://github.com/facebookresearch/co-tracker), [DINOv2](https://github.com/facebookresearch/dinov2), [SAM 2](https://github.com/facebookresearch/sam2), and the [RoboTrack evaluation code](https://github.com/allenai/robotrack).
