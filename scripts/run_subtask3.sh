#!/usr/bin/env bash
cd "$(dirname "$0")/.."

TRAIN="python -m scripts.train_classifier --subtask 3"

for seed in 42 43 44 45 46; do
  $TRAIN --seed $seed --output-dir outputs/st3/baseline_mean_seed$seed
  $TRAIN --seed $seed --pooling markers --output-dir outputs/st3/baseline_markers_seed$seed
done
