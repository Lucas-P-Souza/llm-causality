"""Features describing how the two marked spans of a Sub-Task 3 example relate to each other."""

from __future__ import annotations

import math
import re

from spacy.tokens import Doc

from src.features.base import count_phrases
from src.features.causal_connective_features import MULTI_CAUSAL_CONNS, SINGLE_CAUSAL_CONNS
from src.features.discourse_features import (
    COUNTERCAUSAL_MULTI,
    COUNTERCAUSAL_SINGLE,
    NEG_WORDS,
)

MARKER = re.compile(r"<(/?)(e[01])>")


def parse_spans(text: str) -> tuple[str, tuple[int, int], tuple[int, int]]:
    """Return the text without markers and the character offsets of E0 and E1."""
    pieces, starts, ends, length, last = [], {}, {}, 0, 0
    for match in MARKER.finditer(text):
        pieces.append(text[last : match.start()])
        length += len(pieces[-1])
        last = match.end()
        is_closing, name = match.groups()
        if is_closing:
            ends[name] = length
        else:
            starts[name] = length
    pieces.append(text[last:])
    clean = "".join(pieces)
    # some closing tags are missing in the corpus: those spans run to the end of the text
    e0 = (starts["e0"], ends.get("e0", len(clean)))
    e1 = (starts["e1"], ends.get("e1", len(clean)))
    return clean, e0, e1


def _is_negation(token) -> bool:
    return token.dep_ == "neg" or token.lower_ in NEG_WORDS


def extract_span_pair_features(docs: list[Doc]) -> list[dict[str, float]]:
    """Compute order, distance, linking cues, negation and dependency direction for each pair.

    Each doc must carry its character offsets in doc.user_data["spans"].
    """
    rows: list[dict[str, float]] = []
    for doc in docs:
        e0, e1 = (
            doc.char_span(start, end, alignment_mode="expand")
            for start, end in doc.user_data["spans"]
        )
        first, second = sorted((e0, e1), key=lambda span: span.start)
        between = doc[first.end : max(first.end, second.start)]
        causal = count_phrases(between, MULTI_CAUSAL_CONNS, SINGLE_CAUSAL_CONNS)
        concessive = count_phrases(between, COUNTERCAUSAL_MULTI, COUNTERCAUSAL_SINGLE)
        rows.append(
            {
                "e0_first": float(e0.start < e1.start),
                "nested": float(second.end <= first.end),
                "log_tokens_between": math.log1p(len(between)),
                "causal_conn_between": float(causal > 0),
                "concessive_between": float(concessive > 0),
                "neg_between": float(any(map(_is_negation, between))),
                "neg_in_e0": float(any(map(_is_negation, e0))),
                "neg_in_e1": float(any(map(_is_negation, e1))),
                "e0_governs_e1": float(e0.root.is_ancestor(e1.root)),
                "e1_governs_e0": float(e1.root.is_ancestor(e0.root)),
            }
        )
    return rows
