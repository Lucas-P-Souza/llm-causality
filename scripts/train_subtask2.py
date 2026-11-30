"""Train and evaluate LLM-only or hybrid BIO span extraction for Sub-Task 2."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support
from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

from src.models.span_extractor import SpanExtractor
from src.tasks.subtask2_dataset import (
    IGNORE_INDEX,
    SubTask2Collator,
    SubTask2Dataset,
    bio_to_spans,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments matching the Sub-Task 1 training convention."""
    parser = argparse.ArgumentParser(description="Train Sub-Task 2 span extractor.")
    parser.add_argument("--model", default="roberta-large")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/subtask2_llm_only")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--families", nargs="*", default=[])
    parser.add_argument("--features-dir", default="features_cache")
    return parser.parse_args()


def _span_iou(span_a: Sequence[int], span_b: Sequence[int]) -> float:
    """Compute character-level Intersection-over-Union between two [start, end] spans."""
    inter = max(0, min(span_a[1], span_b[1]) - max(span_a[0], span_b[0]))
    if inter == 0:
        return 0.0
    union = (span_a[1] - span_a[0]) + (span_b[1] - span_b[0]) - inter
    return inter / max(union, 1)


def compute_token_metrics(
    gold_seqs: Sequence[Sequence[int]],
    pred_seqs: Sequence[Sequence[int]],
) -> dict[str, float | list[float]]:
    """Compute token-level macro F1 and per-class precision/recall/F1 ignoring -100."""
    y_true: list[int] = []
    y_pred: list[int] = []
    for gold, pred in zip(gold_seqs, pred_seqs):
        for g, p in zip(gold, pred):
            if g != IGNORE_INDEX:
                y_true.append(int(g))
                y_pred.append(int(p))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    return {
        "dev_token_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "dev_token_precision": [float(v) for v in prec],
        "dev_token_recall": [float(v) for v in rec],
        "dev_token_f1": [float(v) for v in f1],
    }


def compute_span_metrics(
    gold_spans_list: Sequence[Sequence[Sequence[int]]],
    pred_spans_list: Sequence[Sequence[Sequence[int]]],
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute exact-match and IoU-overlap span precision, recall, and F1 on raw gold spans."""
    exact_tp = 0
    overlap_tp = 0
    total_gold = 0
    total_pred = 0

    for gold_spans, pred_spans in zip(gold_spans_list, pred_spans_list):
        gold_tuples = [(int(s[0]), int(s[1])) for s in gold_spans]
        pred_tuples = [(int(s[0]), int(s[1])) for s in pred_spans]
        total_gold += len(gold_tuples)
        total_pred += len(pred_tuples)

        gold_set = set(gold_tuples)
        exact_tp += sum(1 for p in set(pred_tuples) if p in gold_set)

        # Greedy 1-to-1 overlap matching sorted by descending character IoU.
        pairs = [
            (_span_iou(g, p), gi, pi)
            for gi, g in enumerate(gold_tuples)
            for pi, p in enumerate(pred_tuples)
            if _span_iou(g, p) >= iou_threshold
        ]
        pairs.sort(reverse=True)
        used_g: set[int] = set()
        used_p: set[int] = set()
        for _, gi, pi in pairs:
            if gi not in used_g and pi not in used_p:
                used_g.add(gi)
                used_p.add(pi)
                overlap_tp += 1

    def _prf(tp: int) -> tuple[float, float, float]:
        p = tp / total_pred if total_pred else 0.0
        r = tp / total_gold if total_gold else 0.0
        f = (2 * p * r / (p + r)) if (p + r) else 0.0
        return p, r, f

    ex_p, ex_r, ex_f1 = _prf(exact_tp)
    ov_p, ov_r, ov_f1 = _prf(overlap_tp)
    return {
        "dev_span_exact_precision": ex_p,
        "dev_span_exact_recall": ex_r,
        "dev_span_exact_f1": ex_f1,
        "dev_span_overlap_precision": ov_p,
        "dev_span_overlap_recall": ov_r,
        "dev_span_overlap_f1": ov_f1,
    }


def main() -> None:
    """Train SpanExtractor on Sub-Task 2 train split and evaluate on dev split."""
    args = parse_args()
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    train_dataset = SubTask2Dataset(
        "train",
        tokenizer,
        families=args.families,
        features_dir=args.features_dir,
    )
    dev_dataset = SubTask2Dataset(
        "dev",
        tokenizer,
        families=args.families,
        features_dir=args.features_dir,
    )
    num_features = train_dataset.num_features
    model = SpanExtractor(args.model, num_features=num_features)

    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.learning_rate},
            {"params": head_params, "lr": args.head_learning_rate},
        ],
        weight_decay=0.01,
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        warmup_steps=0.1,
        max_grad_norm=1.0,
        bf16=use_bf16,
        seed=args.seed,
        full_determinism=True,
        remove_unused_columns=False,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
    )
    collator = SubTask2Collator(pad_token_id=int(tokenizer.pad_token_id))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        optimizers=(optimizer, None),
    )
    train_result = trainer.train()

    output = trainer.predict(dev_dataset)
    logits = torch.tensor(output.predictions)
    pred_tag_seqs: list[list[int]] = []
    pred_spans_list: list[list[list[int]]] = []
    gold_spans_list: list[list[list[int]]] = []

    for i, row in enumerate(dev_dataset.rows):
        seq_len = len(dev_dataset.offsets[i])
        pred_tags = logits[i, :seq_len].argmax(dim=-1).tolist()
        pred_tag_seqs.append(pred_tags)
        pred_spans_list.append(bio_to_spans(dev_dataset.offsets[i], pred_tags))
        gold_spans_list.append(row["entity"])

    metrics: dict[str, object] = {
        "task": "subtask2",
        "model_name": args.model,
        "seed": args.seed,
        "families": args.families,
        "num_ling_features": num_features,
        **compute_token_metrics(dev_dataset.labels, pred_tag_seqs),
        **compute_span_metrics(gold_spans_list, pred_spans_list),
        "train_loss": float(train_result.training_loss),
        "args": vars(args),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pred_lines = [
        json.dumps(
            {
                "index": row["index"],
                "gold_spans": gold_spans,
                "pred_spans": pred_spans,
            }
        )
        for row, gold_spans, pred_spans in zip(dev_dataset.rows, gold_spans_list, pred_spans_list)
    ]
    (output_dir / "dev_predictions.jsonl").write_text(
        "\n".join(pred_lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
