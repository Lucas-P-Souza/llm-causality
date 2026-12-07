#!/usr/bin/env bash
cd "$(dirname "$0")/.."

TRAIN="python -m scripts.train_classifier"

for seed in 42 43 44 45 46; do
  $TRAIN --seed $seed --output-dir outputs/baseline_seed$seed
  $TRAIN --seed $seed --output-dir outputs/llm_all_seed$seed \
    --families style discourse causal_connectives causal_predicates syntax

  $TRAIN --seed $seed --output-dir outputs/llm_minus_style_seed$seed \
    --families discourse causal_connectives causal_predicates syntax
  $TRAIN --seed $seed --output-dir outputs/llm_minus_discourse_seed$seed \
    --families style causal_connectives causal_predicates syntax
  $TRAIN --seed $seed --output-dir outputs/llm_minus_causal_connectives_seed$seed \
    --families style discourse causal_predicates syntax
  $TRAIN --seed $seed --output-dir outputs/llm_minus_causal_predicates_seed$seed \
    --families style discourse causal_connectives syntax
  $TRAIN --seed $seed --output-dir outputs/llm_minus_syntax_seed$seed \
    --families style discourse causal_connectives causal_predicates

  $TRAIN --seed $seed --output-dir outputs/llm_with_style_seed$seed --families style
  $TRAIN --seed $seed --output-dir outputs/llm_with_discourse_seed$seed --families discourse
  $TRAIN --seed $seed --output-dir outputs/llm_with_causal_connectives_seed$seed --families causal_connectives
  $TRAIN --seed $seed --output-dir outputs/llm_with_causal_predicates_seed$seed --families causal_predicates
  $TRAIN --seed $seed --output-dir outputs/llm_with_syntax_seed$seed --families syntax
done
