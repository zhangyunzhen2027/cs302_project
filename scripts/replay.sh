#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python_bin="${PYTHON:-python}"
output="${1:-runs/replay}"
mkdir -p "$output"

common=(
  --input data/replay/baseline
  --candidates data/replay/candidates
  --masks data/replay/masks
  --config "$output/calibration.json"
)
"$python_bin" cs302_verified_recovery.py calibrate "${common[@]}" --clips data/splits/recovery-pilot-clips.txt
"$python_bin" cs302_verified_recovery.py score "${common[@]}" --clips data/splits/recovery-check-clips.txt \
  --selective-config results/selective-recovery-calibration.json --out "$output/check.json"

"$python_bin" -m scripts.score_pips --input data/replay/baseline --predictions data/replay/pips \
  --clips data/splits/recovery-check-clips.txt --out "$output/pips.json"

"$python_bin" cs302_refined_recovery.py score "${common[@]}" --clips data/splits/recovery-check-clips.txt \
  --offline data/replay/offline --out "$output/refined-check.json"

consensus=(
  --cache data/replay/consensus
  --config "$output/consensus-calibration.json"
)
"$python_bin" cs302_trajectory_consensus.py calibrate "${consensus[@]}" --clips data/splits/recovery-pilot-clips.txt
"$python_bin" cs302_trajectory_consensus.py score "${consensus[@]}" --clips data/splits/recovery-check-clips.txt \
  --out "$output/consensus-check.json"

appearance=(
  --cache data/replay/consensus
  --evidence data/replay/appearance
  --spatial-config "$output/consensus-calibration.json"
  --config "$output/appearance-consensus-calibration.json"
)
"$python_bin" cs302_appearance_consensus.py calibrate "${appearance[@]}" --clips data/splits/recovery-pilot-clips.txt
"$python_bin" cs302_appearance_consensus.py score "${appearance[@]}" --clips data/splits/recovery-check-clips.txt \
  --out "$output/appearance-consensus-check.json" --diagnostics "$output/appearance-consensus-diagnostics.json"
