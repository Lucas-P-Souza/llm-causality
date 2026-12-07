#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="$(command -v python3.10 || command -v python3)"
version="$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
[ "$version" = "3.10" ] || echo "warning: $PYTHON is Python $version, the project uses 3.10" >&2

[ -d .venv ] || "$PYTHON" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm

mkdir -p data
for task in causality-detection causal-candidate-extraction causality-identification; do
  for split in train dev; do
    file="$task-$split.jsonl"
    [ -f "data/$file" ] || curl -fsSL -o "data/$file" \
      "https://zenodo.org/api/records/18183665/files/$file/content"
  done
done

[ -f "data/causenet-precision.jsonl.bz2" ] || curl -fsSL -o "data/causenet-precision.jsonl.bz2" \
  "https://groups.uni-paderborn.de/wdqa/causenet/causality-graphs/causenet-precision.jsonl.bz2"
