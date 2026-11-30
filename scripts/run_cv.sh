#!/usr/bin/env bash
cd "$(dirname "$0")/.."

OUT=${OUT:-outputs/cv}
FEATURES=${FEATURES:-features_cache}
TRAIN="python -m scripts.train_subtask1 --seed 42 --features-dir $FEATURES"

FOLDS=${@:-0 1 2 3 4}

for fold in $FOLDS; do
  $TRAIN --fold $fold --output-dir $OUT/baseline_fold$fold
  $TRAIN --fold $fold --output-dir $OUT/llm_all_fold$fold \
    --families style discourse causal_connectives causal_predicates syntax
done
