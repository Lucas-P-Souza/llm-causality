"""External commonsense causal knowledge features backed by CauseNet-Precision."""

from __future__ import annotations

import bz2
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import spacy
from spacy.tokens import Doc

from src.features.base import doc_words

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
CAUSENET_BZ2 = DATA_DIR / "causenet-precision.jsonl.bz2"
CAUSENET_LEMMA_TSV = DATA_DIR / "causenet-precision-lemma.tsv"

CONTENT_POS = {"NOUN", "VERB", "ADJ", "PROPN"}
MIN_SUPPORT = 2
# Require a token gap >= 2 to ignore adjacent noun compounds (e.g., "bomb blast").
MIN_TOKEN_GAP = 2


def _build_lemma_cache(bz2_path: Path, tsv_path: Path) -> None:
    """Build a compact lemmatized (cause, effect, support) TSV cache from CauseNet bz2.

    Args:
        bz2_path: Path to the raw causenet-precision.jsonl.bz2 archive.
        tsv_path: Destination TSV path for merged lemmatized causal pairs.
    """
    if not bz2_path.exists():
        raise FileNotFoundError(
            f"Missing CauseNet archive at {bz2_path}. Run 'bash setup.sh' to download it."
        )

    raw_pairs: list[tuple[str, str, int]] = []
    word_parts: set[str] = set()
    with bz2.open(bz2_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rel = row["causal_relation"]
            cause = rel["cause"]["concept"].strip().lower()
            effect = rel["effect"]["concept"].strip().lower()
            support = len(row.get("sources", []))
            if not cause or not effect:
                continue
            raw_pairs.append((cause, effect, support))
            word_parts.update(w for w in cause.split("_") if w)
            word_parts.update(w for w in effect.split("_") if w)

    # Lemmatize unique vocabulary parts once using spaCy (no dataset text is touched).
    nlp_lem = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    sorted_words = sorted(word_parts)
    word_to_lemma: dict[str, str] = {}
    for word, doc in zip(sorted_words, nlp_lem.pipe(sorted_words, batch_size=2048)):
        word_to_lemma[word] = doc[0].lemma_.lower() if len(doc) == 1 else word

    merged: dict[tuple[str, str], int] = defaultdict(int)
    for cause, effect, support in raw_pairs:
        norm_c = "_".join(word_to_lemma.get(w, w) for w in cause.split("_") if w)
        norm_e = "_".join(word_to_lemma.get(w, w) for w in effect.split("_") if w)
        if not norm_c or not norm_e or norm_c == norm_e:
            continue
        merged[(norm_c, norm_e)] += support

    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = tsv_path.with_suffix(".tsv.tmp")
    with tmp_path.open("w", encoding="utf-8") as out:
        for (cause, effect), support in merged.items():
            out.write(f"{cause}\t{effect}\t{support}\n")
    tmp_path.replace(tsv_path)


@lru_cache(maxsize=2)
def load_causenet_graph(
    bz2_path: Path = CAUSENET_BZ2,
    tsv_path: Path = CAUSENET_LEMMA_TSV,
) -> tuple[dict[str, dict[str, int]], set[str]]:
    """Load the lemmatized CauseNet directed adjacency map and concept vocabulary.

    Args:
        bz2_path: Path to the raw CauseNet-Precision bz2 archive.
        tsv_path: Path to the derived compact TSV cache.

    Returns:
        Tuple of (adjacency mapping cause -> {effect: support}, set of all known concepts).
    """
    if not tsv_path.exists():
        _build_lemma_cache(bz2_path, tsv_path)

    adj: dict[str, dict[str, int]] = defaultdict(dict)
    known: set[str] = set()
    with tsv_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            cause, effect, sup_str = line.rstrip("\n").split("\t")
            adj[cause][effect] = int(sup_str)
            known.add(cause)
            known.add(effect)
    return dict(adj), known


def _extract_concept_positions(doc: Doc, known: set[str]) -> dict[str, list[set[int]]]:
    """Extract lemmatized unigram, bigram, and trigram concepts matching CauseNet.

    Args:
        doc: Parsed spaCy Doc object.
        known: Set of lemmatized CauseNet concepts.

    Returns:
        Mapping from matched concept string to list of covered word-index sets.
    """
    words = doc_words(doc)
    positions: dict[str, list[set[int]]] = defaultdict(list)

    for idx, tok in enumerate(words):
        if tok.is_stop or tok.pos_ not in CONTENT_POS:
            continue
        lemma = tok.lemma_.lower()
        if len(lemma) >= 2 and lemma in known:
            positions[lemma].append({idx})

    # Multi-word CauseNet concepts use underscore separators (e.g., "heart_attack").
    for idx in range(len(words) - 1):
        t1, t2 = words[idx], words[idx + 1]
        if t1.is_stop and t2.is_stop:
            continue
        bigram = f"{t1.lemma_.lower()}_{t2.lemma_.lower()}"
        if bigram in known:
            positions[bigram].append({idx, idx + 1})
        if idx + 2 < len(words):
            t3 = words[idx + 2]
            trigram = f"{t1.lemma_.lower()}_{t2.lemma_.lower()}_{t3.lemma_.lower()}"
            if trigram in known:
                positions[trigram].append({idx, idx + 1, idx + 2})

    return positions


def _has_separated_occurrence(
    spans_c: list[set[int]],
    spans_e: list[set[int]],
    min_gap: int = MIN_TOKEN_GAP,
) -> bool:
    """Return True if any (cause, effect) occurrence pair is disjoint and spaced apart."""
    for idx_c in spans_c:
        for idx_e in spans_e:
            if idx_c & idx_e:
                continue
            if min(abs(a - b) for a in idx_c for b in idx_e) >= min_gap:
                return True
    return False


def extract_causenet_features(docs: list[Doc]) -> list[dict[str, float]]:
    """Extract sentence-level CauseNet causal-pair presence, support strength, and rate.

    Args:
        docs: Parsed spaCy Doc objects for one dataset split.

    Returns:
        List of feature dicts aligned with the input docs.
    """
    adj, known = load_causenet_graph()
    rows: list[dict[str, float]] = []

    for doc in docs:
        n_words = max(len(doc_words(doc)), 1)
        positions = _extract_concept_positions(doc, known)
        concepts = list(positions)
        concept_set = set(concepts)

        pair_count = 0
        max_log_support = 0.0
        for cause in concepts:
            targets = adj.get(cause)
            if not targets:
                continue
            for effect in concept_set:
                if effect == cause:
                    continue
                support = targets.get(effect, 0)
                if support < MIN_SUPPORT:
                    continue
                if _has_separated_occurrence(positions[cause], positions[effect]):
                    pair_count += 1
                    log_sup = math.log1p(support)
                    if log_sup > max_log_support:
                        max_log_support = log_sup

        rows.append(
            {
                "has_causenet_pair": float(pair_count > 0),
                "causenet_max_log_support": max_log_support,
                "causenet_pair_rate": pair_count / n_words,
            }
        )
    return rows


def extract_causenet_pair_features(
    e0_docs: list[Doc],
    e1_docs: list[Doc],
) -> list[dict[str, float]]:
    """Extract directional CauseNet features between <e0> and <e1> spans for Sub-Task 3.

    Args:
        e0_docs: Parsed spaCy Doc objects for <e0> candidate spans.
        e1_docs: Parsed spaCy Doc objects for <e1> candidate spans.

    Returns:
        List of directional feature dicts aligned with the input span pairs.
    """
    adj, known = load_causenet_graph()
    rows: list[dict[str, float]] = []

    for doc0, doc1 in zip(e0_docs, e1_docs):
        c0 = set(_extract_concept_positions(doc0, known))
        c1 = set(_extract_concept_positions(doc1, known))

        max_01 = 0.0
        for a in c0:
            targets = adj.get(a)
            if not targets:
                continue
            for b in c1:
                if a != b and targets.get(b, 0) >= MIN_SUPPORT:
                    max_01 = max(max_01, math.log1p(targets[b]))

        max_10 = 0.0
        for b in c1:
            targets = adj.get(b)
            if not targets:
                continue
            for a in c0:
                if a != b and targets.get(a, 0) >= MIN_SUPPORT:
                    max_10 = max(max_10, math.log1p(targets[a]))

        rows.append(
            {
                "causenet_e0_to_e1": float(max_01 > 0.0),
                "causenet_e1_to_e0": float(max_10 > 0.0),
                "causenet_e0_to_e1_max_log_sup": max_01,
                "causenet_e1_to_e0_max_log_sup": max_10,
                "causenet_dir_diff": max_01 - max_10,
            }
        )
    return rows
