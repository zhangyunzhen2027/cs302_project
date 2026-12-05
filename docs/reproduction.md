# Reproduction

The GPU steps generate tracker predictions and image evidence from the original videos. The [saved-prediction replay](#replay-from-saved-predictions) checks the published scores using the files included in the repository.

## Environment setup

Run the commands from the root of the repository. The tested environment was Linux with Python 3.12. RoboTracker-Warp uses the separate environment below.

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

RoboTracker-Warp uses the official CoWTracker stack and noncommercial weights. Its upstream evaluation needs approximately 47 GB of GPU memory. [Upstream Warp setup](https://github.com/allenai/robotrack/blob/a731bd9f1fe4fe742929cf14c7b58300c19899c3/README.md#robotracker-warp-and-cowtracker)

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

## Replay from saved predictions

Use the CPU PyTorch installation under [environment setup](#environment-setup). The repository includes predictions, image evidence and annotations for the 13 pilot and 20 evaluation clips.

```bash
bash scripts/replay.sh
```

The final scores are in `runs/replay/appearance-consensus-check.json`. The PIPs scores are in `runs/replay/pips.json`.
