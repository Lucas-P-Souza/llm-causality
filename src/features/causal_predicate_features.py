"""Causal predicate lemma features covering verbs, nouns, and resultatives [1, 3]."""

from __future__ import annotations

from spacy.tokens import Doc

from src.features.base import doc_words

CAUSAL_PREDICATES = {
    "cause",
    "trigger",
    "lead",
    "result",
    "resultant",
    "spark",
    "provoke",
    "induce",
    "force",
    "prevent",
    "stop",
    "block",
    "prompt",
    "bring",
    "reason",
    "effect",
    "consequence",
    "outcome",
    "fallout",
    "aftermath",
}


def extract_causal_predicate_features(docs: list[Doc]) -> list[dict[str, float]]:
    """Count causal predicate lemmas normalized by word count per doc.

    Args:
        docs: Parsed spaCy Doc objects for one dataset split.

    Returns:
        List of feature dicts aligned with the input docs.
    """
    rows: list[dict[str, float]] = []
    for doc in docs:
        words = doc_words(doc)
        n_words = max(len(words), 1)
        count = sum(1 for t in words if t.lemma_.lower() in CAUSAL_PREDICATES)
        rows.append(
            {
                "has_causal_pred": float(count > 0),
                "causal_pred_rate": count / n_words,
            }
        )
    return rows
