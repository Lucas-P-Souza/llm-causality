#!/usr/bin/env bash
cd "$(dirname "$0")/.."

OUT=${OUT:-outputs/cv}
FEATURES=${FEATURES:-features_cache}
TRAIN="python -m scripts.train_classifier --seed 42 --features-dir $FEATURES"

FOLDS=${@:-0 1 2 3 4}

for fold in $FOLDS; do
  $TRAIN --fold $fold --output-dir $OUT/baseline_fold$fold
  $TRAIN --fold $fold --output-dir $OUT/llm_all_fold$fold \
    --families style discourse causal_connectives causal_predicates syntax

  $TRAIN --fold $fold --output-dir $OUT/llm_minus_style_fold$fold \
    --families discourse causal_connectives causal_predicates syntax
  $TRAIN --fold $fold --output-dir $OUT/llm_minus_discourse_fold$fold \
    --families style causal_connectives causal_predicates syntax
  $TRAIN --fold $fold --output-dir $OUT/llm_minus_causal_connectives_fold$fold \
    --families style discourse causal_predicates syntax
  $TRAIN --fold $fold --output-dir $OUT/llm_minus_causal_predicates_fold$fold \
    --families style discourse causal_connectives syntax
  $TRAIN --fold $fold --output-dir $OUT/llm_minus_syntax_fold$fold \
    --families style discourse causal_connectives causal_predicates

  $TRAIN --fold $fold --output-dir $OUT/llm_with_style_fold$fold --families style
  $TRAIN --fold $fold --output-dir $OUT/llm_with_discourse_fold$fold --families discourse
  $TRAIN --fold $fold --output-dir $OUT/llm_with_causal_connectives_fold$fold --families causal_connectives
  $TRAIN --fold $fold --output-dir $OUT/llm_with_causal_predicates_fold$fold --families causal_predicates
  $TRAIN --fold $fold --output-dir $OUT/llm_with_syntax_fold$fold --families syntax
done
