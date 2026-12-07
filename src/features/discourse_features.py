"""Discourse, negation-scope, countercausal, modal, sentiment, and readability features [3, 6]."""

from __future__ import annotations

import textstat
from spacy.tokens import Doc, Token
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.features.base import count_phrases, doc_words
from src.features.causal_predicate_features import CAUSAL_VERBS

NEG_WORDS = {"not", "n't", "never", "without", "neither", "none", "no"}
CAUSAL_SCOPE_VERBS = CAUSAL_VERBS | {"lead"}
CAUSAL_SCOPE_MARKERS = {"because", "due", "since", "as"}
COUNTERCAUSAL_MULTI = ("even though", "even if", "in spite of")
COUNTERCAUSAL_SINGLE = {"despite", "although", "though", "regardless", "irrespective"}
CONTRAST_WORDS = {"however", "but", "whereas", "yet", "nevertheless", "while"}


def _has_causal_negation_scope(neg_tokens: list[Token]) -> bool:
    """Return True if any negation governs a causal verb or a causal subordinate marker."""
    for token in neg_tokens:
        head = token.head
        if head.lemma_.lower() in CAUSAL_SCOPE_VERBS:
            return True
        if any(sub.lower_ in CAUSAL_SCOPE_MARKERS for sub in head.subtree):
            return True
    return False


def extract_discourse_features(docs: list[Doc]) -> list[dict[str, float]]:
    """Compute negation, causal negation scope, concessives, contrast, modals, VADER, and readability.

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
        neg_tokens = [t for t in doc if t.dep_ == "neg" or t.lower_ in NEG_WORDS]
        conc_count = count_phrases(doc, COUNTERCAUSAL_MULTI, COUNTERCAUSAL_SINGLE)
        contrast = any(t.lower_ in CONTRAST_WORDS for t in doc)
        modal_count = sum(1 for t in doc if t.tag_ == "MD")
        compound = float(analyzer.polarity_scores(doc.text)["compound"])
        fk_grade = float(textstat.flesch_kincaid_grade(doc.text))
        rows.append(
            {
                "has_neg": float(len(neg_tokens) > 0),
                "neg_scope_causal": float(_has_causal_negation_scope(neg_tokens)),
                "countercausal_conc": float(conc_count > 0),
                "contrast_conn": float(contrast),
                "modal_rate": modal_count / n_words,
                "vader_compound": compound,
                "flesch_grade": fk_grade,
            }
        )
    return rows
