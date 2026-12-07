#!/usr/bin/env bash
cd "$(dirname "$0")/.."

TRAIN="python -m scripts.train_classifier"
ALL="style discourse causal_connectives causal_predicates syntax"

python -m scripts.extract_features --task subtask1
python -m scripts.extract_features --task subtask2
python -m scripts.extract_features --task subtask3

for seed in 42 43 44 45 46; do
  $TRAIN --seed $seed --output-dir outputs/dev_final/baseline_seed$seed
  $TRAIN --seed $seed --output-dir outputs/dev_final/llm_all_v2_seed$seed --families $ALL

  python -m scripts.train_subtask2 --seed $seed --output-dir outputs/st2/baseline_seed$seed
  python -m scripts.train_subtask2 --seed $seed --output-dir outputs/st2/llm_all_seed$seed --families $ALL

  $TRAIN --subtask 3 --seed $seed --output-dir outputs/st3/baseline_mean_seed$seed
  $TRAIN --subtask 3 --pooling markers --seed $seed --output-dir outputs/st3/baseline_markers_seed$seed
  $TRAIN --subtask 3 --pooling markers --seed $seed --output-dir outputs/st3/llm_all_markers_seed$seed --families $ALL
  $TRAIN --subtask 3 --pooling markers --seed $seed --output-dir outputs/st3/llm_pair_markers_seed$seed --families span_pair
  $TRAIN --subtask 3 --pooling markers --seed $seed --output-dir outputs/st3/llm_all_pair_markers_seed$seed --families $ALL span_pair
done

for fold in 0 1 2 3 4; do
  $TRAIN --model roberta-base --fold $fold --output-dir outputs/cv_base/baseline_fold$fold
  $TRAIN --model roberta-base --fold $fold --output-dir outputs/cv_base/llm_all_fold$fold --families $ALL
  $TRAIN --fold $fold --output-dir outputs/cv_causenet/llm_with_causenet_fold$fold --families causenet
  $TRAIN --fold $fold --output-dir outputs/cv_causenet/llm_all6_fold$fold --families $ALL causenet
done
