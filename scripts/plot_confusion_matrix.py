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
    parser.add_argument("--title", default="")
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
        display_labels=["non causal", "causal"],
        normalize="true",
        values_format=".1%",
        cmap="Blues",
        colorbar=False,
    )
    display.ax_.set_title(args.title or f"{len(args.runs)} runs, dev")
    display.figure_.tight_layout()
    display.figure_.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
