import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="outputs/cv")
    args = parser.parse_args()

    frames = []
    for path in sorted(Path(args.runs_dir).glob("*_fold*/dev_predictions.jsonl")):
        config, fold = path.parent.name.rsplit("_fold", 1)
        frames.append(pd.read_json(path, lines=True).assign(config=config, fold=int(fold)))
    predictions = pd.concat(frames)
    print(predictions.groupby("config").size().to_string())


if __name__ == "__main__":
    main()
