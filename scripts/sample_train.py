"""Sample balanced causal and non-causal sentences from Sub-Task 1 train split."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "causality-detection-train.jsonl"
OUT_PATH = DATA_PATH.parent / "samples"

CAUSAL_PATH = OUT_PATH / "causal_samples.txt"
UNCAUSAL_PATH = OUT_PATH / "uncausal_samples.txt"


def write_text(sample: list[dict], path: Path) -> None:
    """Write sampled JSONL rows into a numbered plain-text file.

    Args:
        sample: List of dataset row dicts containing a 'text' field.
        path: Destination .txt file path.
    """
    lines = [f"[{i:02d}] {row['text']}\n" for i, row in enumerate(sample, start=1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Parse CLI args and save balanced random samples of train sentences."""
    parser = argparse.ArgumentParser(description="Sample train sentences by causal label.")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line]
    write_text(rng.sample([row for row in rows if row["label"] == 1], args.n), CAUSAL_PATH)
    write_text(rng.sample([row for row in rows if row["label"] == 0], args.n), UNCAUSAL_PATH)


if __name__ == "__main__":
    main()
