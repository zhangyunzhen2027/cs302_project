# Experiment appendix

The earlier recovery experiments use the same 20 videos as the [main comparison](../README.md#final-comparison). The public-video comparisons further below use 265 RoboTrack-Bench clips and the same official metric definitions.

## Main consensus evaluation protocol

The final method uses the original RoboTrack visibility decision at 0.60 for the single trackers and the pooled confidence. Its radius and model priors were selected by comparing nine spatial configurations on the 13 pilot videos. The temporal switch penalty was also tried on the pilot and the best pilot result came from the spatial rule. The 20-video comparison uses the selected spatial rule. The prior 265-video experiments below motivated which model set to test. [Pilot grid](../results/consensus-calibration.json) · [Per-video scores](../results/consensus-check.json)

## Image evidence for tracker confidence

The settings for each row were selected on the same 13 pilot videos. The 20-video comparison keeps the spatial rule fixed. Relative DINOv2 cosine similarity and signed SAM object support adjust each track's weight in both the location vote and the visibility average. A missing SAM region contributes zero. The final rule enables the additional weights on disagreements of eight normalized pixels or more.

| Evidence for consensus | AJ ↑ | OA ↑ |
| --- | ---: | ---: |
| Spatial only | 69.049 | 91.380 |
| DINOv2 only | 69.128 | 91.410 |
| SAM only | 69.170 | 91.478 |
| **DINOv2 and SAM** | 69.244 | 91.504 |

In a diagnostic restricted to 2,915 annotated visible point-frames where the trackers differ by at least four pixels and only some candidates are within four pixels of the target, the highest tracker confidence picks a correct candidate in 2,307 cases. The highest DINOv2 similarity picks a correct candidate in 1,764 cases. SAM supports at least one candidate in 704 of these cases. This comparison isolates candidate ranking on ambiguous visible frames. [Pilot settings](../results/appearance-consensus-calibration.json) · [Per-video evaluation](../results/appearance-consensus-check.json) · [Diagnostic counts](../results/appearance-consensus-diagnostics.json)

## Recovery ablations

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

Earlier variants use their recorded visibility policies. [Single-candidate report](../results/recovery-check.json) · [SAM visibility report](../results/sam-recovery-check.json) · [Multi-candidate report](../results/multi-recovery-check.json) · [Selective recovery report](../results/selective-recovery-check.json)

![AJ ablation chart on the 20 evaluation videos](../figures/aj-ablation.png)

[Editable SVG](../figures/aj-ablation.svg) · [Chart data](../data/plot-data/aj-ablation.csv)

### Earlier recovery-only comparison

On this split, CoTracker3 scored 63.536 AJ at the earlier project cutoff of 0.60 and 64.801 AJ at the calibrated cutoff of 0.75. The recovery-and-position-refinement comparison uses the original RoboTrack evaluator rule for both CoTracker3 passes. The earlier recovery-only experiments below used the calibrated cutoff selected on the eight-video simulation validation split. Candidate search triggers after at least three consecutive frames below 0.60. PIPs uses the evaluator default and is rescored from its cached predictions with the same query points and annotation arrays as the recovery run. [Threshold comparison data](../data/plot-data/aj-ablation.csv)

| Method | AJ ↑ | δ avg ↑ | OA ↑ | Reappearance δ avg ↑ |
| --- | ---: | ---: | ---: | ---: |
| Previous selective recovery, threshold 0.75 | 64.787 | 77.814 | 89.451 | 59.762 |
| Recovery with the later-frame confirmation removed, threshold 0.75 | 64.747 | 77.809 | 89.392 | 60.000 |
| **Final verified recovery, threshold 0.75** | **64.840** | 77.754 | 89.511 | 59.762 |

In this earlier comparison, later-frame confirmation adds 0.093 AJ points relative to the same recovery pipeline without that check. The final rule adds 88 visible predictions. Of these, 49 are visible in the annotations and 48 fall within four normalized pixels of the annotated target. [Full evaluation report](../results/verified-recovery-check.json)

### Position refinement on the final 20-video split

| Method | AJ |
| --- | ---: |
| CoTracker3 | 63.536 |
| Verified recovery only | 63.571 |
| Position refinement only | 64.029 |
| Recovery and position refinement | **64.063** |

The position weights and four-pixel agreement radius come from the pilot experiments. Candidate acceptance retains its previously calibrated evidence checks. The recovery-and-position-refinement comparison uses the same visibility rule for the original CoTracker3 output in both rows. [Reproducible per-video scores](../results/refined-recovery-check.json)

## Baselines and learned position fusion

| Method on the 265-video split | AJ | δ avg | OA |
| --- | ---: | ---: | ---: |
| PIPs | 42.019 | 60.597 | 80.151 |
| CoTracker3 Offline | 60.777 | 73.287 | 86.182 |
| CoTracker3 Online | 62.829 | 75.841 | 87.329 |
| CoTracker3 Online, threshold 0.75 | 63.276 | 75.841 | 86.159 |
| DINOv2 direct matching | 18.291 | 33.442 | 52.886 |
| Fixed-weight fusion | 49.106 | 62.759 | 87.329 |
| Learned position fusion | 62.468 | 75.512 | 87.329 |
| Learned fusion with visibility calibration | 62.870 | 75.512 | 86.325 |

The fixed fusion uses 15% of the DINOv2 position. The learned fusion predicts a position weight. The additional visibility head predicts the chance that a visible forecast is within the localization tolerance. The mixed visibility weight of 0.25, its threshold of 0.65, and the standalone threshold of 0.75 were selected on the eight-video simulation validation split. [Complete per-video results](../results/robotrack-public.json) · [Simulation validation results](../results/simulation-validation.json)

### Prepare synthetic tracks and train

Install the [environment and model dependencies](reproduction.md#environment-setup) first. Run these commands from the repository root. The seeded subset retains up to 48 points per clip and gives preference to points that return after an occlusion.

```bash
SIM=runs/simulation
DINO=models/dinov2-small
CO=vendor/co-tracker
python cs302_sim_subset.py --out "$SIM" --hf-cache inputs/hf-cache --train-houses 12 \
  --val-houses 4 --points 48 --seed 302 --revision b2d8d2417b70c4ed87e76c8d7e682e491548dbb7
diff data/splits/sim-train.txt "$SIM/train.txt"
diff data/splits/sim-val.txt "$SIM/val.txt"

python cs302_robotrack.py prepare --data-root "$SIM/clips" --cache "$SIM/predictions" \
  --cotracker-repo "$CO" --dino "$DINO"
python cs302_robotrack.py train --cache "$SIM/predictions" --clips "$SIM/train.txt" \
  --head "$SIM/fusion.pt"
python cs302_robotrack.py train-visibility --cache "$SIM/predictions" --clips "$SIM/train.txt" \
  --head "$SIM/fusion.pt" --visibility-head "$SIM/visibility.pt"
python cs302_robotrack.py score --cache "$SIM/predictions" --clips "$SIM/val.txt" \
  --head "$SIM/fusion.pt" --visibility-head "$SIM/visibility.pt" --visibility-weight 0.25 \
  --visibility-threshold 0.65 --base-threshold 0.75 --out "$SIM/validation.json"
```

### Evaluate the public subset

```bash
python scripts/download_benchmark.py --public --out inputs/RoboTrack-Bench-public
DATA=inputs/RoboTrack-Bench-public
PUBLIC=runs/public
mkdir -p "$PUBLIC"
for mode in online offline; do
  python scripts/export_cotracker_baseline.py --repo "$CO" --mode "$mode" --data-root "$DATA" \
    --skip-missing-egoexo4d --save-predictions "$PUBLIC/pred_cotracker3_$mode" \
    --out "$PUBLIC/cotracker3_$mode.json"
done

git clone https://github.com/aharley/pips.git vendor/pips
git -C vendor/pips checkout a05a120bd3896eeb1ab28346c00e78543ff83df5
hf download aharley/pips model-000200000.pth --local-dir models/pips
python cs302_pips.py --repo vendor/pips --checkpoint models/pips/model-000200000.pth \
  --data-root "$DATA" --out "$PUBLIC/pips" --skip-missing-egoexo4d
python cs302_robotrack.py prepare --data-root "$DATA" --cache "$PUBLIC/rematch" \
  --base-predictions "$PUBLIC/pred_cotracker3_online" --dino "$DINO" --skip-missing-egoexo4d
python cs302_robotrack.py score --cache "$PUBLIC/rematch" --head "$SIM/fusion.pt" \
  --visibility-head "$SIM/visibility.pt" --visibility-weight 0.25 --visibility-threshold 0.65 \
  --base-threshold 0.75 --pips-predictions "$PUBLIC/pips" \
  --second-base "$PUBLIC/pred_cotracker3_offline" --data-root "$DATA" --out "$PUBLIC/comparison.json"
```

## Prior SAM and DINOv2 recovery pipeline

![Recovery and position refinement workflow](../figures/algorithm.png)

### Recovery and position refinement

1. **Find a lost interval.** CoTracker3 predicts coordinates and confidence from the original query. A run of low-confidence frames triggers the candidate search.
2. **Propose within SAM regions.** Prompt SAM 2.1 with the original query. Match intermediate and final DINOv2 features against the query and up to two confident pre-gap positions. Select up to four separated space-time peaks, with one full-image option available when masks drift or are missing.
3. **Verify backward and retrack forward.** Reverse CoTracker3 predictions check each candidate against trusted references. A finite-difference update uses two nearby probes to refine the candidate when its reverse check improves. CoTracker3 then propagates the selected point forward. The final variant also uses up to 16 frames from the verified backward path.
4. **Accept a recovery.** A candidate with nearby SAM support, sufficient confidence and low reverse cost needs at least two confirmations within the next 32 frames. On a confirmation frame, the high-confidence original track and recovered track must agree within two normalized pixels. The accepted proposal supplies coordinates and visibility for a previously missing frame.
5. **Refine visible positions.** Run the offline CoTracker3 checkpoint on the same query. When both trajectories see the point and agree within four normalized pixels, use 60% of the original position and 40% of the offline position.

All model checkpoints stay frozen. The code is organized into [candidate generation](../cs302_multi_recovery.py), [recovery verification](../cs302_verified_recovery.py), and [position refinement](../cs302_refined_recovery.py).

![Candidate search coverage](../figures/candidate-diagnostics.png)

### Reproduce the earlier recovery pipeline from video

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

## Other recovery experiments

Use the recovery pipeline's video, baseline, and mask paths from the commands above. The following commands recreate the original reverse-refined single candidate and compare it with the multi-candidate paths. The SAM visibility experiment has a separate mask cache that samples predicted coordinates.

```bash
RUN=runs/full
DATA=inputs/RoboTrack-Bench
CO=vendor/co-tracker
DINO=models/dinov2-small
SAM=models/sam2/sam2.1_hiera_tiny.pt

for split in pilot check; do
  ids="data/splits/recovery-$split-clips.txt"
  python cs302_recovery.py prepare --input "$RUN/baseline" --data-root "$DATA" \
    --clips "$ids" --cache "$RUN/single" --cotracker-repo "$CO" --dino "$DINO" --loop-refine
  python cs302_sam_recovery.py prepare --input "$RUN/baseline" --recovery "$RUN/single" --clips "$ids" \
    --data-root "$DATA" --mask-cache "$RUN/sam-visibility" --repo vendor/sam2 --checkpoint "$SAM"
done

python cs302_sam_recovery.py calibrate --input "$RUN/baseline" --recovery "$RUN/single" \
  --clips data/splits/recovery-pilot-clips.txt --mask-cache "$RUN/sam-visibility" \
  --config "$RUN/sam-visibility-calibration.json"
python cs302_sam_recovery.py score --input "$RUN/baseline" --recovery "$RUN/single" \
  --clips data/splits/recovery-check-clips.txt --mask-cache "$RUN/sam-visibility" \
  --config "$RUN/sam-visibility-calibration.json" --out "$RUN/sam-visibility-results.json"

python cs302_multi_recovery.py calibrate --input "$RUN/baseline" --cache "$RUN/candidates" \
  --clips data/splits/recovery-pilot-clips.txt --config "$RUN/multi-calibration.json"
python cs302_multi_recovery.py score --input "$RUN/baseline" --cache "$RUN/candidates" \
  --clips data/splits/recovery-check-clips.txt --single "$RUN/single" \
  --config "$RUN/multi-calibration.json" --out "$RUN/multi-results.json"
```

The temporal gate and DINOv2 correspondence adapter were trained on the same simulation training list. The raw temporal-gate experiment uses single-candidate caches with geometric refinement disabled.

```bash
python cs302_recovery.py prepare --input "$SIM/predictions" --data-root "$SIM/clips" \
  --cache "$SIM/single" --cotracker-repo "$CO" --dino "$DINO"
python cs302_recovery.py fit-gate --input "$SIM/predictions" --cache "$SIM/single" \
  --clips "$SIM/train.txt" --gate "$SIM/temporal-gate.pt"
python cs302_dino_adapter.py --input "$SIM/predictions" --data-root "$SIM/clips" \
  --clips "$SIM/train.txt" --dino "$DINO" --out "$SIM/dino-adapter.pt"

python cs302_recovery.py prepare --input "$RUN/baseline" --data-root "$DATA" \
  --clips data/splits/recovery-pilot-clips.txt --cache "$RUN/single-unrefined" --cotracker-repo "$CO" --dino "$DINO"
python cs302_recovery.py score --input "$RUN/baseline" --cache "$RUN/single-unrefined" \
  --clips data/splits/recovery-pilot-clips.txt --gate "$SIM/temporal-gate.pt" --out "$RUN/temporal-pilot.json"
python cs302_recovery.py prepare --input "$RUN/baseline" --data-root "$DATA" \
  --clips data/splits/recovery-pilot-clips.txt --cache "$RUN/adapter-recovery" --cotracker-repo "$CO" \
  --dino "$DINO" --adapter "$SIM/dino-adapter.pt"
python cs302_recovery.py score --input "$RUN/baseline" --cache "$RUN/adapter-recovery" \
  --clips data/splits/recovery-pilot-clips.txt --out "$RUN/adapter-pilot.json"
```

[Temporal gate report](../results/recovery-pilot.json) · [Adapter report](../results/recovery-adapted-pilot.json)

## External tracker comparison

These earlier experiments use frozen external trackers and the 265-clip public split.

| Method | AJ | δ avg | OA |
| --- | ---: | ---: | ---: |
| AllTracker | 63.049 | 76.409 | 87.168 |
| RoboTracker | 63.904 | 76.852 | 86.709 |
| CoWTracker | 64.614 | 76.998 | 88.899 |
| RoboTracker-Warp | 66.815 | 78.838 | 89.666 |
| Six-tracker consensus | 68.567 | 81.290 | 89.759 |
| Three-tracker consensus | 68.609 | 81.268 | 89.707 |

Use the upstream RoboTrack evaluators for AllTracker, RoboTracker, CoWTracker and RoboTracker-Warp. Export predictions in source-pixel coordinates into `pred_alltracker`, `pred_robotracker`, `pred_cowtracker`, and `pred_robotracker-warp` under `runs/public`. The full preset also reads the two CoTracker3 prediction folders above. Use the official Warp environment for CoWTracker-based models. [Upstream evaluator instructions](https://github.com/allenai/robotrack#evaluation-on-robotrack-bench) · [External tracker results and ablations](../results/robotrack-consensus.json)

```bash
python cs302_consensus.py prepare --preset full --data-root inputs/RoboTrack-Bench-public \
  --predictions runs/public --cache runs/public/consensus --skip-missing-egoexo4d
python cs302_consensus.py score --cache runs/public/consensus --ablate \
  --out runs/public/consensus.json
```

The seven-clip SAM mask-prior pilot is in [robotrack-sam-pilot.json](../results/robotrack-sam-pilot.json), with clip IDs in [the SAM pilot manifest](../data/splits/sam-pilot-clips.txt).
