import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score


def macro_f1(predictions):
    return f1_score(predictions["y_true"], predictions["y_pred"], average="macro")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="outputs/cv")
    args = parser.parse_args()

    frames = []
    for path in sorted(Path(args.runs_dir).glob("*_fold*/dev_predictions.jsonl")):
        config, fold = path.parent.name.rsplit("_fold", 1)
        frames.append(pd.read_json(path, lines=True).assign(config=config, fold=int(fold)))
    predictions = pd.concat(frames)

    per_fold = predictions.groupby(["config", "fold"]).apply(macro_f1, include_groups=False).unstack()
    table = pd.DataFrame(
        {
            "pooled_f1": predictions.groupby("config").apply(macro_f1, include_groups=False),
            "fold_mean": per_fold.mean(axis=1),
            "fold_std": per_fold.std(axis=1),
            "delta_vs_baseline": (per_fold - per_fold.loc["baseline"]).mean(axis=1),
            "sentences": predictions.groupby("config").size(),
        }
    )
    print(table.sort_values("pooled_f1", ascending=False).round(4).to_string())


if __name__ == "__main__":
    main()
