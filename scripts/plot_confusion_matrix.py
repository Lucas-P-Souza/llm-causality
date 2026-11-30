import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "runs", nargs="+", help="run directories containing dev_predictions.jsonl"
    )
    parser.add_argument("--output", default="outputs/confusion_matrix.png")
    return parser.parse_args()


def main():
    args = parse_args()
    predictions = pd.concat(
        pd.read_json(Path(run) / "dev_predictions.jsonl", lines=True)
        for run in args.runs
    )
    display = ConfusionMatrixDisplay.from_predictions(
        predictions["y_true"],
        predictions["y_pred"],
    )
    display.figure_.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
