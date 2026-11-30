"""Compare candidate linguistic features (ours vs. papers) across 5 train batches."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import spacy
import textstat
from sklearn.model_selection import StratifiedKFold
from spacy.tokens import Doc, Token
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

TRAIN_PATH = Path(__file__).resolve().parent.parent / "data" / "causality-detection-train.jsonl"

SPEECH_VERBS = {"say", "tell", "claim", "state", "report", "ask", "add"}
NEG_WORDS = {"not", "n't", "never", "without", "neither", "none", "no"}

MULTI_CONCESSIVES = ["even though", "even if", "in spite of"]
SINGLE_CONCESSIVES = {
    "though", "although", "despite", "regardless", "irrespective", "however", "nevertheless", "whereas"
}

MULTI_CAUSAL_CONNS = [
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
]
SINGLE_CAUSAL_CONNS = {"because", "therefore", "thus", "hence", "consequently"}
AMBIGUOUS_CAUSAL_CONNS = {"since", "as"}

CAUSAL_PREDS = {
    "cause", "trigger", "lead", "result", "resultant", "spark", "provoke",
    "induce", "force", "prevent", "stop", "block", "prompt", "bring",
    "reason", "effect", "consequence", "outcome", "fallout", "aftermath",
}


def count_phrases(text: str, multi_phrases: list[str], single_words: set[str]) -> int:
    """Count multi-word phrases first, remove them, then count remaining single-word matches.

    Args:
        text: Lowercased space-separated token string.
        multi_phrases: Multi-word expressions ordered before single tokens.
        single_words: Single-word tokens to match after multi-word removal.

    Returns:
        Total number of phrase and word occurrences without double counting.
    """
    count = 0
    rest = text
    for phrase in multi_phrases:
        matches = re.findall(rf"\b{re.escape(phrase)}\b", rest)
        count += len(matches)
        rest = re.sub(rf"\b{re.escape(phrase)}\b", " ", rest)
    tokens = rest.split()
    count += sum(1 for tok in tokens if tok in single_words)
    return count


def max_tree_depth(doc: Doc) -> int:
    """Compute the maximum dependency tree depth of a spaCy document."""
    def depth(token: Token) -> int:
        children = list(token.children)
        return 1 if not children else 1 + max(depth(c) for c in children)

    roots = [t for t in doc if t.head == t]
    return max((depth(r) for r in roots), default=0)


def extract_our_features(doc: Doc) -> dict[str, float]:
    """Extract features motivated by manual inspection of train and causal syntax."""
    words = [t for t in doc if not t.is_punct and not t.is_space]
    n_words = max(len(words), 1)
    norm_text = " ".join(t.lower_ for t in doc)

    neg_count = sum(1 for t in doc if t.dep_ == "neg" or t.lower_ in NEG_WORDS)
    concessive_count = count_phrases(norm_text, MULTI_CONCESSIVES, SINGLE_CONCESSIVES)

    causal_conn_count = count_phrases(norm_text, MULTI_CAUSAL_CONNS, SINGLE_CAUSAL_CONNS)
    causal_conn_count += sum(
        1 for t in doc if t.lower_ in AMBIGUOUS_CAUSAL_CONNS and t.dep_ == "mark"
    )
    causal_conn_count += sum(1 for t in doc if t.lower_ == "following" and t.dep_ == "prep")
    causal_pred_count = sum(1 for t in words if t.lemma_.lower() in CAUSAL_PREDS)

    advcl_count = sum(1 for t in doc if t.dep_ == "advcl")
    mark_count = sum(1 for t in doc if t.dep_ == "mark")
    has_passive = float(any(t.dep_ in {"nsubjpass", "auxpass"} for t in doc))
    has_to_advcl = float(
        any(t.lower_ == "to" and t.tag_ == "TO" and t.head.dep_ == "advcl" for t in doc)
    )
    vbg_count = sum(1 for t in doc if t.tag_ == "VBG")
    speech_verbs = sum(1 for t in words if t.lemma_.lower() in SPEECH_VERBS and t.pos_ == "VERB")

    return {
        "has_neg": float(neg_count > 0),
        "neg_rate": neg_count / n_words,
        "has_concessive": float(concessive_count > 0),
        "concessive_rate": concessive_count / n_words,
        "has_causal_conn": float(causal_conn_count > 0),
        "causal_conn_rate": causal_conn_count / n_words,
        "has_causal_pred": float(causal_pred_count > 0),
        "causal_pred_rate": causal_pred_count / n_words,
        "has_to_advcl": has_to_advcl,
        "vbg_rate": vbg_count / n_words,
        "has_advcl": float(advcl_count > 0),
        "advcl_rate": advcl_count / n_words,
        "has_mark": float(mark_count > 0),
        "mark_rate": mark_count / n_words,
        "has_passive": has_passive,
        "tree_depth": float(max_tree_depth(doc)),
        "speech_verb_rate": speech_verbs / n_words,
    }


def extract_paper_features(doc: Doc, analyzer: SentimentIntensityAnalyzer) -> dict[str, float]:
    """Extract surface, modal, sentiment, and readability indicators from [5, 6]."""
    words = [t for t in doc if not t.is_punct and not t.is_space]
    n_words = max(len(words), 1)
    lower_words = [t.lower_ for t in words]

    avg_word_len = sum(len(t.text) for t in words) / n_words
    ttr = len(set(lower_words)) / n_words
    has_quote = float(any(t.text in {'"', "``", "''", "“", "”", "'"} for t in doc))
    long_words = sum(1 for t in words if len(t.text) >= 7)
    modal_count = sum(1 for t in doc if t.tag_ == "MD")
    compound = float(analyzer.polarity_scores(doc.text)["compound"])
    fk_grade = float(textstat.flesch_kincaid_grade(doc.text))

    return {
        "n_words": float(len(words)),
        "avg_word_len": avg_word_len,
        "ttr": ttr,
        "has_quote": has_quote,
        "long_word_rate": long_words / n_words,
        "modal_rate": modal_count / n_words,
        "vader_compound": compound,
        "vader_abs_sent": abs(compound),
        "flesch_grade": fk_grade,
    }


def print_table(
    title: str,
    rows: list[dict[str, float]],
    labels: np.ndarray,
    batches: list[np.ndarray],
) -> None:
    """Print class means, global difference, and 5-batch sign consistency for each feature."""
    print(f"\n=== {title} ===")
    print(f"{'Feature':<22} | {'Causal':>7} | {'NonCau':>7} | {'Diff':>7} | {'5-Batch':>15}")
    print("-" * 68)
    for name in rows[0]:
        vals = np.array([r[name] for r in rows], dtype=float)
        m1 = float(vals[labels == 1].mean())
        m0 = float(vals[labels == 0].mean())
        diff = m1 - m0
        b_diffs = [float(vals[i][labels[i] == 1].mean() - vals[i][labels[i] == 0].mean()) for i in batches]
        same = sum((d > 0) == (diff > 0) for d in b_diffs if diff != 0)
        std = float(np.std(b_diffs, ddof=1))
        print(f"{name:<22} | {m1:>7.3f} | {m0:>7.3f} | {diff:>+7.3f} | {same}/5 (±{std:.3f})")


def main() -> None:
    """Run statistical feature comparison across 5 stratified random batches on train."""
    rows = [json.loads(line) for line in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if line]
    texts = [r["text"] for r in rows]
    labels = np.array([int(r["label"]) for r in rows])

    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    analyzer = SentimentIntensityAnalyzer()
    docs = list(nlp.pipe(texts, batch_size=128))
    ours_rows = [extract_our_features(doc) for doc in docs]
    papers_rows = [extract_paper_features(doc, analyzer) for doc in docs]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    batches = [idx for _, idx in skf.split(np.zeros(len(labels)), labels)]

    print(f"Train sentences: {len(labels)} ({int(labels.sum())} causal, {int((labels == 0).sum())} noncausal)")
    print_table("NOSSAS FEATURES (leitura manual + sintaxe causal)", ours_rows, labels, batches)
    print_table("FEATURES DOS ARTIGOS (Krickl [5] & Ormeno-Arriagada [6])", papers_rows, labels, batches)


if __name__ == "__main__":
    main()
