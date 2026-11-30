"""Surface and stylistic features inspired by Krickl & Kirrane [5]."""

from __future__ import annotations

from spacy.tokens import Doc

from src.features.base import doc_words

SPEECH_VERBS = {"say", "tell", "claim", "state", "report", "ask", "add"}
QUOTES = {'"', "``", "''", "“", "”", "'"}
LONG_WORD_MIN_LEN = 7


def extract_style_features(
    docs: list[Doc],
    long_word_min_len: int = LONG_WORD_MIN_LEN,
) -> list[dict[str, float]]:
    """Compute sentence length, word length, TTR, quotes, speech verbs, and long-word rate.

    Args:
        docs: Parsed spaCy Doc objects for one dataset split.
        long_word_min_len: Minimum character length to count a word as long.

    Returns:
        List of feature dicts aligned with the input docs.
    """
    rows: list[dict[str, float]] = []
    for doc in docs:
        words = doc_words(doc)
        n_words = max(len(words), 1)
        lower_words = [t.lower_ for t in words]
        speech_verbs = sum(
            1 for t in words if t.lemma_.lower() in SPEECH_VERBS and t.pos_ == "VERB"
        )
        rows.append(
            {
                "n_words": float(len(words)),
                "avg_word_len": sum(len(t.text) for t in words) / n_words,
                "ttr": len(set(lower_words)) / n_words,
                "has_quote": float(any(t.text in QUOTES for t in doc)),
                "speech_verb_rate": speech_verbs / n_words,
                "long_word_rate": sum(1 for t in words if len(t.text) >= long_word_min_len)
                / n_words,
            }
        )
    return rows
