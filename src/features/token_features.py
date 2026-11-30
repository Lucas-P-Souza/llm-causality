"""Token-level linguistic feature extractors and packed .npz caching for Sub-Task 2."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from spacy.tokens import Doc, Token

from src.features.causal_connective_features import (
    CONDITIONAL_WORDS,
    MULTI_CAUSAL_CONNS,
    SINGLE_CAUSAL_CONNS,
    TEMPORAL_WORDS,
)
from src.features.causal_predicate_features import (
    AGENT_CAUSAL_VERBS,
    CAUSAL_VERBS,
    MOTIVE_PHRASES,
    MOTIVE_VERBS,
    NOMINAL_CAUSES,
    PHRASAL_DEPS,
    PHRASAL_HEADS,
)
from src.features.discourse_features import (
    CAUSAL_SCOPE_MARKERS,
    CAUSAL_SCOPE_VERBS,
    CONTRAST_WORDS,
    COUNTERCAUSAL_MULTI,
    COUNTERCAUSAL_SINGLE,
    NEG_WORDS,
)
from src.features.style_features import QUOTES, SPEECH_VERBS

TokenExtractorFn = Callable[[Doc], list[dict[str, float]]]


def _phrase_token_mask(
    doc: Doc,
    multi_phrases: Sequence[str],
    single_words: set[str],
) -> list[bool]:
    """Mark tokens belonging to multi-word phrases first, then remaining single words."""
    lower = [t.lower_ for t in doc]
    n_tok = len(lower)
    mask = [False] * n_tok
    split_phrases = [phrase.split() for phrase in multi_phrases]

    for parts in split_phrases:
        size = len(parts)
        for idx in range(n_tok - size + 1):
            if any(mask[idx : idx + size]):
                continue
            if lower[idx : idx + size] == parts:
                for pos in range(idx, idx + size):
                    mask[pos] = True

    for idx, tok in enumerate(lower):
        if not mask[idx] and tok in single_words:
            mask[idx] = True
    return mask


def _token_depth(token: Token) -> int:
    """Compute dependency-tree depth of a token relative to its sentence root (0 at root)."""
    depth = 0
    cur = token
    while cur.head != cur and depth < 64:
        cur = cur.head
        depth += 1
    return depth


def extract_style_token_features(doc: Doc) -> list[dict[str, float]]:
    """Extract surface position, length, punctuation, quote, and speech-verb flags per token."""
    denom = max(len(doc) - 1, 1)
    return [
        {
            "rel_pos": t.i / denom,
            "word_len": float(len(t.text)),
            "is_punct": float(t.is_punct),
            "is_quote": float(t.text in QUOTES),
            "is_speech_verb": float(t.lemma_.lower() in SPEECH_VERBS and t.pos_ == "VERB"),
        }
        for t in doc
    ]


def extract_discourse_token_features(doc: Doc) -> list[dict[str, float]]:
    """Extract negation, causal negation scope, concessive, contrast, and modal flags per token."""
    conc_mask = _phrase_token_mask(doc, COUNTERCAUSAL_MULTI, COUNTERCAUSAL_SINGLE)
    rows: list[dict[str, float]] = []
    for idx, t in enumerate(doc):
        is_neg = t.dep_ == "neg" or t.lower_ in NEG_WORDS
        in_neg_scope = False
        if is_neg:
            head = t.head
            in_neg_scope = head.lemma_.lower() in CAUSAL_SCOPE_VERBS or any(
                sub.lower_ in CAUSAL_SCOPE_MARKERS for sub in head.subtree
            )
        rows.append(
            {
                "is_neg": float(is_neg),
                "in_neg_causal_scope": float(in_neg_scope),
                "is_concessive": float(conc_mask[idx]),
                "is_contrast": float(t.lower_ in CONTRAST_WORDS),
                "is_modal": float(t.tag_ == "MD"),
            }
        )
    return rows


def extract_causal_connective_token_features(doc: Doc) -> list[dict[str, float]]:
    """Extract explicit causal connective, conditional, for+VBG, and temporal flags per token."""
    conn_mask = _phrase_token_mask(doc, MULTI_CAUSAL_CONNS, SINGLE_CAUSAL_CONNS)
    for_ving_indices: set[int] = set()
    for t in doc:
        if t.lower_ == "for":
            vbg_children = [c for c in t.children if c.tag_ == "VBG"]
            if vbg_children:
                for_ving_indices.add(t.i)
                for child in vbg_children:
                    for_ving_indices.add(child.i)

    return [
        {
            "is_causal_conn": float(conn_mask[idx]),
            "is_conditional": float(t.lower_ in CONDITIONAL_WORDS and t.dep_ == "mark"),
            "is_for_ving": float(t.i in for_ving_indices),
            "is_temporal_conn": float(t.lower_ in TEMPORAL_WORDS and t.dep_ in {"prep", "mark"}),
        }
        for idx, t in enumerate(doc)
    ]


def extract_causal_predicate_token_features(doc: Doc) -> list[dict[str, float]]:
    """Extract POS-filtered causal verb, phrasal, nominal, agent, and motive flags per token."""
    motive_phrase_mask = _phrase_token_mask(doc, MOTIVE_PHRASES, set())
    phrasal_indices: set[int] = set()
    for t in doc:
        if t.pos_ == "VERB" and t.lemma_.lower() in PHRASAL_HEADS:
            matches = [
                c for c in t.children if c.dep_ in {"prep", "prt", "dobj"} and c.lower_ in PHRASAL_DEPS
            ]
            if matches:
                phrasal_indices.add(t.i)
                for child in matches:
                    phrasal_indices.add(child.i)

    rows: list[dict[str, float]] = []
    for idx, t in enumerate(doc):
        is_motive = motive_phrase_mask[idx] or (
            t.lemma_.lower() in MOTIVE_VERBS
            and (
                t.tag_ == "VBG"
                or t.dep_ in {"advcl", "xcomp"}
                or any(c.tag_ == "TO" for c in t.children)
            )
        )
        rows.append(
            {
                "is_causal_verb": float(t.pos_ == "VERB" and t.lemma_.lower() in CAUSAL_VERBS),
                "is_phrasal_causal": float(t.i in phrasal_indices),
                "is_nominal_cause": float(t.pos_ == "NOUN" and t.lemma_.lower() in NOMINAL_CAUSES),
                "is_causal_agent": float(
                    t.dep_ == "agent" and t.head.lemma_.lower() in AGENT_CAUSAL_VERBS
                ),
                "is_motive_purpose": float(is_motive),
            }
        )
    return rows


def extract_syntax_token_features(doc: Doc) -> list[dict[str, float]]:
    """Extract core dependency, POS, purpose-infinitive, and tree-depth features per token."""
    return [
        {
            "dep_advcl": float(t.dep_ == "advcl"),
            "dep_mark": float(t.dep_ == "mark"),
            "dep_prep": float(t.dep_ == "prep"),
            "dep_xcomp": float(t.dep_ == "xcomp"),
            "dep_nsubj": float(t.dep_ == "nsubj"),
            "dep_dobj": float(t.dep_ == "dobj"),
            "dep_root": float(t.dep_ == "ROOT"),
            "is_passive": float(t.dep_ in {"nsubjpass", "auxpass"}),
            "pos_verb": float(t.pos_ == "VERB"),
            "pos_noun": float(t.pos_ in {"NOUN", "PROPN"}),
            "is_to_advcl": float(t.lower_ == "to" and t.tag_ == "TO" and t.head.dep_ == "advcl"),
            "token_depth": float(_token_depth(t)),
        }
        for t in doc
    ]


TOKEN_EXTRACTORS: dict[str, TokenExtractorFn] = {
    "style": extract_style_token_features,
    "discourse": extract_discourse_token_features,
    "causal_connectives": extract_causal_connective_token_features,
    "causal_predicates": extract_causal_predicate_token_features,
    "syntax": extract_syntax_token_features,
}


def build_token_matrix(
    docs: list[Doc],
    families: Sequence[str],
    extractors: dict[str, TokenExtractorFn] = TOKEN_EXTRACTORS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Build packed token-level feature matrix and spaCy character spans for a dataset split.

    Args:
        docs: Parsed spaCy Doc objects for one dataset split.
        families: Ordered family names to extract per token.
        extractors: Mapping from family name to token-level extractor function.

    Returns:
        Tuple of (X float32 (T_total, m), char_spans int32 (T_total, 2),
        doc_offsets int32 (N + 1,), feature_names, family_names).
    """
    doc_offsets = [0]
    span_rows: list[tuple[int, int]] = []
    family_rows: dict[str, list[dict[str, float]]] = {family: [] for family in families}

    for doc in docs:
        doc_offsets.append(doc_offsets[-1] + len(doc))
        span_rows.extend((t.idx, t.idx + len(t.text)) for t in doc)
        for family in families:
            family_rows[family].extend(extractors[family](doc))

    blocks: list[np.ndarray] = []
    feature_names: list[str] = []
    family_names: list[str] = []
    for family in families:
        rows = family_rows[family]
        cols = list(rows[0].keys())
        mat = np.array([[row[c] for c in cols] for row in rows], dtype=np.float32)
        blocks.append(mat)
        feature_names.extend(f"{family}__{c}" for c in cols)
        family_names.extend([family] * len(cols))

    X = np.hstack(blocks)
    if not np.isfinite(X).all():
        raise ValueError("Token feature matrix contains NaN or Inf values.")

    char_spans = np.array(span_rows, dtype=np.int32)
    offsets_arr = np.array(doc_offsets, dtype=np.int32)
    return X, char_spans, offsets_arr, feature_names, family_names


def save_token_npz(
    path: str | Path,
    indices: Sequence[str],
    doc_offsets: np.ndarray,
    char_spans: np.ndarray,
    X: np.ndarray,
    feature_names: Sequence[str],
    family_names: Sequence[str],
) -> None:
    """Save packed token-level features and metadata in an allow_pickle=False .npz cache."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        indices=np.array(indices, dtype=str),
        doc_offsets=doc_offsets.astype(np.int32),
        char_spans=char_spans.astype(np.int32),
        X=X.astype(np.float32),
        feature_names=np.array(feature_names, dtype=str),
        family_names=np.array(family_names, dtype=str),
    )
