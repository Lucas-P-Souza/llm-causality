"""Causal connective features with syntactic disambiguation for ambiguous cues."""

from __future__ import annotations

from spacy.tokens import Doc

from src.features.base import count_phrases, doc_words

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
SUBORDINATING_CONNS = {"since", "as"}


def extract_causal_connective_features(docs: list[Doc]) -> list[dict[str, float]]:
    """Count explicit and syntactically disambiguated causal connectives per doc.

    Args:
        docs: Parsed spaCy Doc objects for one dataset split.

    Returns:
        List of feature dicts aligned with the input docs.
    """
    rows: list[dict[str, float]] = []
    for doc in docs:
        words = doc_words(doc)
        n_words = max(len(words), 1)
        count = count_phrases(doc, MULTI_CAUSAL_CONNS, SINGLE_CAUSAL_CONNS)
        # Filter "since"/"as" to subordinating clauses to skip temporal/prepositional uses.
        count += sum(1 for t in doc if t.lower_ in SUBORDINATING_CONNS and t.dep_ == "mark")
        # Keep "following" only as a preposition ("following the blast"), not as a verb.
        count += sum(1 for t in doc if t.lower_ == "following" and t.dep_ == "prep")
        rows.append(
            {
                "has_causal_conn": float(count > 0),
                "causal_conn_rate": count / n_words,
            }
        )
    return rows
