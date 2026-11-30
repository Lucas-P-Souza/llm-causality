"""Discourse, negation, modal, sentiment, and readability features [3, 6]."""

from __future__ import annotations

import textstat
from spacy.tokens import Doc
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.features.base import count_phrases, doc_words

NEG_WORDS = {"not", "n't", "never", "without", "neither", "none", "no"}
MULTI_CONCESSIVES = ("even though", "even if", "in spite of")
SINGLE_CONCESSIVES = {
    "though",
    "although",
    "despite",
    "regardless",
    "irrespective",
    "however",
    "nevertheless",
    "whereas",
}


def extract_discourse_features(docs: list[Doc]) -> list[dict[str, float]]:
    """Compute negation, concessives, modals, VADER sentiment, and readability per doc.

    Args:
        docs: Parsed spaCy Doc objects for one dataset split.

    Returns:
        List of feature dicts aligned with the input docs.
    """
    # Load the VADER lexicon once per batch rather than once per sentence.
    analyzer = SentimentIntensityAnalyzer()
    rows: list[dict[str, float]] = []
    for doc in docs:
        words = doc_words(doc)
        n_words = max(len(words), 1)
        neg_count = sum(1 for t in doc if t.dep_ == "neg" or t.lower_ in NEG_WORDS)
        concessive_count = count_phrases(doc, MULTI_CONCESSIVES, SINGLE_CONCESSIVES)
        modal_count = sum(1 for t in doc if t.tag_ == "MD")
        compound = float(analyzer.polarity_scores(doc.text)["compound"])
        fk_grade = float(textstat.flesch_kincaid_grade(doc.text))
        rows.append(
            {
                "has_neg": float(neg_count > 0),
                "neg_rate": neg_count / n_words,
                "modal_rate": modal_count / n_words,
                "has_concessive": float(concessive_count > 0),
                "concessive_rate": concessive_count / n_words,
                "vader_compound": compound,
                "vader_abs_sent": abs(compound),
                "flesch_grade": fk_grade,
            }
        )
    return rows
