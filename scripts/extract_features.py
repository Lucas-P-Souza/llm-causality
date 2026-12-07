"""Extract, scale, and cache linguistic feature matrices for all three sub-tasks."""

from __future__ import annotations

import argparse
from pathlib import Path

import spacy

ROOT = Path(__file__).resolve().parent.parent

from src.features.base import ExtractorFn, build_matrix, read_jsonl, save_npz, scale_splits
from src.features.causal_connective_features import extract_causal_connective_features
from src.features.causal_predicate_features import extract_causal_predicate_features
from src.features.causenet_features import extract_causenet_features
from src.features.discourse_features import extract_discourse_features
from src.features.span_pair_features import extract_span_pair_features, parse_spans
from src.features.style_features import extract_style_features
from src.features.syntax_features import extract_syntax_features
from src.features.token_features import TOKEN_EXTRACTORS, build_token_matrix, save_token_npz

EXTRACTORS: dict[str, ExtractorFn] = {
    "style": extract_style_features,
    "discourse": extract_discourse_features,
    "causal_connectives": extract_causal_connective_features,
    "causal_predicates": extract_causal_predicate_features,
    "syntax": extract_syntax_features,
    "causenet": extract_causenet_features,
}

TASK_PREFIX = {
    "subtask1": "causality-detection",
    "subtask2": "causal-candidate-extraction",
    "subtask3": "causality-identification",
}


def main() -> None:
    """Parse CLI args, extract train/dev features with spaCy, scale, and save .npz caches."""
    parser = argparse.ArgumentParser(description="Extract linguistic feature caches.")
    parser.add_argument("--task", default="subtask1", choices=sorted(TASK_PREFIX))
    parser.add_argument(
        "--families",
        nargs="+",
        default=None,
        choices=list(EXTRACTORS),
    )
    args = parser.parse_args()

    available = TOKEN_EXTRACTORS if args.task == "subtask2" else EXTRACTORS
    families = args.families if args.families is not None else list(available)
    unknown = sorted(set(families) - set(available))
    if unknown:
        parser.error(f"Unsupported families for {args.task}: {unknown}")

    data_dir = ROOT / "data"
    cache_dir = ROOT / "features_cache"
    prefix = TASK_PREFIX[args.task]

    train_rows = read_jsonl(data_dir / f"{prefix}-train.jsonl")
    dev_rows = read_jsonl(data_dir / f"{prefix}-dev.jsonl")
    extractors = EXTRACTORS
    if args.task == "subtask3":
        extractors = {**EXTRACTORS, "span_pair": extract_span_pair_features}
        families = [*families, "span_pair"]
        for row in train_rows + dev_rows:
            row["text"], *row["spans"] = parse_spans(row["text"])

    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    train_docs = list(nlp.pipe([r["text"] for r in train_rows], batch_size=128))
    dev_docs = list(nlp.pipe([r["text"] for r in dev_rows], batch_size=128))
    if args.task == "subtask3":
        for doc, row in zip(train_docs + dev_docs, train_rows + dev_rows):
            doc.user_data["spans"] = row["spans"]

    if args.task != "subtask2":
        X_train, feat_names, fam_names = build_matrix(train_docs, families, extractors)
        X_dev, dev_feat_names, _ = build_matrix(dev_docs, families, extractors)
        assert feat_names == dev_feat_names

        X_train, X_dev = scale_splits(X_train, X_dev)
        save_npz(
            cache_dir / f"{args.task}_train.npz",
            [r["index"] for r in train_rows],
            X_train,
            feat_names,
            fam_names,
        )
        save_npz(
            cache_dir / f"{args.task}_dev.npz",
            [r["index"] for r in dev_rows],
            X_dev,
            feat_names,
            fam_names,
        )
    else:
        X_train, tr_spans, tr_offsets, feat_names, fam_names = build_token_matrix(
            train_docs, families, TOKEN_EXTRACTORS
        )
        X_dev, dev_spans, dev_offsets, dev_feat_names, _ = build_token_matrix(
            dev_docs, families, TOKEN_EXTRACTORS
        )
        assert feat_names == dev_feat_names

        X_train, X_dev = scale_splits(X_train, X_dev)
        save_token_npz(
            cache_dir / f"{args.task}_train.npz",
            [r["index"] for r in train_rows],
            tr_offsets,
            tr_spans,
            X_train,
            feat_names,
            fam_names,
        )
        save_token_npz(
            cache_dir / f"{args.task}_dev.npz",
            [r["index"] for r in dev_rows],
            dev_offsets,
            dev_spans,
            X_dev,
            feat_names,
            fam_names,
        )

    print(f"Saved {args.task} train {X_train.shape} and dev {X_dev.shape} to {cache_dir}")


if __name__ == "__main__":
    main()
