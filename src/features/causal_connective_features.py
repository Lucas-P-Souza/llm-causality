"""Causal connective, conditional, purpose-gerund, and temporal-cue features."""

from __future__ import annotations

from spacy.tokens import Doc

from src.features.base import count_phrases

MULTI_CAUSAL_CONNS = (
    "as a result of",
    "in the wake of",
    "in response to",
    "in order to",
    "in order that",
    "in a bid to",
    "as a result",
    "because of",
    "due to",
    "owing to",
    "thanks to",
    "so that",
)
SINGLE_CAUSAL_CONNS = {"because", "therefore", "thus", "hence", "consequently"}
CONDITIONAL_WORDS = {"if", "unless"}
TEMPORAL_WORDS = {"after", "following", "when", "before", "amid", "since"}


def extract_causal_connective_features(docs: list[Doc]) -> list[dict[str, float]]:
    """Extract explicit causal connectives, conditionals, for+VBG, and temporal connectors.

    Args:
        docs: Parsed spaCy Doc objects for one dataset split.

    Returns:
        List of feature dicts aligned with the input docs.
    """
    rows: list[dict[str, float]] = []
    for doc in docs:
        explicit_count = count_phrases(doc, MULTI_CAUSAL_CONNS, SINGLE_CAUSAL_CONNS)
        conditional = any(t.lower_ in CONDITIONAL_WORDS and t.dep_ == "mark" for t in doc)
        # Corpus-adapted reason construction ("arrested for protesting", "fined for blocking").
        for_ving = any(
            t.lower_ == "for" and any(child.tag_ == "VBG" for child in t.children)
            for t in doc
        )
        # Corpus-adapted news temporal links ("after X", "following X") that often express cause.
        temporal_conn = any(
            t.lower_ in TEMPORAL_WORDS and t.dep_ in {"prep", "mark"} for t in doc
        )
        rows.append(
            {
                "has_causal_conn": float(explicit_count > 0),
                "conditional": float(conditional),
                "for_ving": float(for_ving),
                "temporal_conn": float(temporal_conn),
            }
        )
    return rows
