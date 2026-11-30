"""Syntactic dependency, clause-structure, and tree-depth features."""

from __future__ import annotations

import math

from spacy.tokens import Doc, Token


def max_tree_depth(doc: Doc) -> int:
    """Compute the maximum dependency tree depth of a parsed spaCy Doc.

    Args:
        doc: Parsed spaCy Doc object.

    Returns:
        Maximum path length in tokens from a root token down to a leaf.
    """
    def depth(token: Token) -> int:
        children = list(token.children)
        return 1 if not children else 1 + max(depth(child) for child in children)

    roots = [t for t in doc if t.head == t]
    return max((depth(root) for root in roots), default=0)


def extract_syntax_features(docs: list[Doc]) -> list[dict[str, float]]:
    """Compute log dependency counts, purpose infinitives, xcomp, passive voice, and tree depth.

    Args:
        docs: Parsed spaCy Doc objects for one dataset split.

    Returns:
        List of feature dicts aligned with the input docs.
    """
    rows: list[dict[str, float]] = []
    for doc in docs:
        advcl_count = sum(1 for t in doc if t.dep_ == "advcl")
        mark_count = sum(1 for t in doc if t.dep_ == "mark")
        has_xcomp = any(t.dep_ == "xcomp" for t in doc)
        has_passive = any(t.dep_ in {"nsubjpass", "auxpass"} for t in doc)
        # Capture purpose clauses like "to prevent" while skipping "to + location".
        has_to_advcl = any(
            t.lower_ == "to" and t.tag_ == "TO" and t.head.dep_ == "advcl" for t in doc
        )
        rows.append(
            {
                "advcl_log": math.log1p(advcl_count),
                "mark_log": math.log1p(mark_count),
                "has_to_advcl": float(has_to_advcl),
                "has_xcomp": float(has_xcomp),
                "has_passive": float(has_passive),
                "tree_depth": float(max_tree_depth(doc)),
            }
        )
    return rows
