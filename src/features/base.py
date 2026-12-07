"""Shared utilities to assemble, validate, scale, and cache linguistic feature matrices."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from spacy.tokens import Doc, Token

FAMILY_NAMES = (
    "style",
    "discourse",
    "causal_connectives",
    "causal_predicates",
    "syntax",
    "causenet",
)

ExtractorFn = Callable[[list[Doc]], list[dict[str, float]]]


def doc_words(doc: Doc) -> list[Token]:
    """Return non-punctuation, non-whitespace tokens from a parsed spaCy Doc.

    Args:
        doc: Parsed spaCy Doc object.

    Returns:
        List of word-like tokens excluding punctuation and whitespace.
    """
    return [t for t in doc if not t.is_punct and not t.is_space]


def count_phrases(
    doc: Doc,
    multi_phrases: Sequence[str],
    single_words: set[str],
) -> int:
    """Count multi-word phrases first, remove them, then count single-word matches.

    Args:
        doc: Parsed spaCy Doc object.
        multi_phrases: Multi-word expressions checked before single tokens.
        single_words: Lowercased single-word tokens to count after removal.

    Returns:
        Total number of phrase and word occurrences without double counting.
    """
    count = 0
    rest = " ".join(t.lower_ for t in doc)
    # Remove multi-word spans first so their parts are not recounted as single words.
    for phrase in multi_phrases:
        rest, hits = re.subn(rf"\b{re.escape(phrase)}\b", " ", rest)
        count += hits
    return count + sum(1 for tok in rest.split() if tok in single_words)


def read_jsonl(path: str | Path) -> list[dict]:
    """Load non-empty lines from a JSONL file into a list of dicts."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def build_matrix(
    docs: list[Doc],
    families: Sequence[str],
    extractors: dict[str, ExtractorFn],
) -> tuple[np.ndarray, list[str], list[str]]:
    """Run selected feature extractors on parsed docs and concatenate them column-wise.

    Args:
        docs: Parsed spaCy Doc objects for one split.
        families: Ordered family names to extract.
        extractors: Mapping from family name to extractor function.

    Returns:
        Tuple of (feature matrix float32 (N, m), column names, family name per column).
    """
    blocks: list[np.ndarray] = []
    feature_names: list[str] = []
    family_names: list[str] = []
    for family in families:
        rows = extractors[family](docs)
        cols = list(rows[0].keys())
        mat = np.array([[row[c] for c in cols] for row in rows], dtype=np.float32)
        blocks.append(mat)
        feature_names.extend(f"{family}__{c}" for c in cols)
        family_names.extend([family] * len(cols))

    X = np.hstack(blocks)
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN or Inf values.")
    return X, feature_names, family_names


def scale_splits(
    X_train: np.ndarray,
    X_dev: np.ndarray,
    clip_limit: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize features on train only and clip extreme z-scores.

    Args:
        X_train: Raw training feature matrix of shape (N_train, m).
        X_dev: Raw development feature matrix of shape (N_dev, m).
        clip_limit: Symmetric z-score bound applied after scaling.

    Returns:
        Tuple of scaled and clipped float32 matrices (X_train_scaled, X_dev_scaled).
    """
    scaler = StandardScaler()
    # Clip extreme z-scores from short sentences to keep linear projection stable.
    X_train_scaled = np.clip(scaler.fit_transform(X_train), -clip_limit, clip_limit)
    X_dev_scaled = np.clip(scaler.transform(X_dev), -clip_limit, clip_limit)
    return X_train_scaled.astype(np.float32), X_dev_scaled.astype(np.float32)


def save_npz(
    path: str | Path,
    indices: Sequence[str],
    X: np.ndarray,
    feature_names: Sequence[str],
    family_names: Sequence[str],
) -> None:
    """Save feature matrix and metadata in the Contract 1 .npz format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        indices=np.array(indices, dtype=str),
        X=X.astype(np.float32),
        feature_names=np.array(feature_names, dtype=str),
        family_names=np.array(family_names, dtype=str),
    )
