import argparse
import json
import random
from pathlib import Path

TRAIN_PATH = Path(__file__).resolve().parent.parent / "data" / "causality-detection-train.jsonl"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def save_txt(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"[{i:02d}] {row['text']}\n" for i, row in enumerate(rows, start=1)]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [json.loads(line) for line in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if line]
    causal = [r for r in rows if r["label"] == 1]
    noncausal = [r for r in rows if r["label"] == 0]

    rng = random.Random(args.seed)
    save_txt(rng.sample(causal, args.n), OUT_DIR / "sample_causal.txt")
    save_txt(rng.sample(noncausal, args.n), OUT_DIR / "sample_noncausal.txt")
    print(f"Saved {args.n} causal and {args.n} noncausal sentences in {OUT_DIR}")


if __name__ == "__main__":
    main()
