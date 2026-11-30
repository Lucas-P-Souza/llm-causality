"""Syntactic dependency, clause-structure, and tree-depth features."""

from __future__ import annotations

from spacy.tokens import Doc, Token

from src.features.base import doc_words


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
    """Compute dependency rates, purpose infinitives, passive voice, VBG, and tree depth.

    Args:
        docs: Parsed spaCy Doc objects for one dataset split.

    Returns:
        List of feature dicts aligned with the input docs.
    """
    rows: list[dict[str, float]] = []
    for doc in docs:
        words = doc_words(doc)
        n_words = max(len(words), 1)
        advcl_count = sum(1 for t in doc if t.dep_ == "advcl")
        mark_count = sum(1 for t in doc if t.dep_ == "mark")
        prep_count = sum(1 for t in doc if t.dep_ == "prep")
        xcomp_count = sum(1 for t in doc if t.dep_ == "xcomp")
        vbg_count = sum(1 for t in doc if t.tag_ == "VBG")
        has_passive = float(any(t.dep_ in {"nsubjpass", "auxpass"} for t in doc))
        # Capture purpose clauses like "to prevent" while skipping "to + location".
        has_to_advcl = float(
            any(t.lower_ == "to" and t.tag_ == "TO" and t.head.dep_ == "advcl" for t in doc)
        )
        rows.append(
            {
                "has_advcl": float(advcl_count > 0),
                "advcl_rate": advcl_count / n_words,
                "has_mark": float(mark_count > 0),
                "mark_rate": mark_count / n_words,
                "has_to_advcl": has_to_advcl,
                "prep_rate": prep_count / n_words,
                "xcomp_rate": xcomp_count / n_words,
                "has_passive": has_passive,
                "vbg_rate": vbg_count / n_words,
                "tree_depth": float(max_tree_depth(doc)),
            }
        )
    return rows
