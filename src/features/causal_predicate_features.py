"""Causal predicate features using POS-filtered verbs, phrasals, nouns, agents, and motives."""

from __future__ import annotations

from spacy.tokens import Doc

from src.features.base import count_phrases, doc_words

# Exclude standalone "lead" (handled as phrasal "lead to") and require pos_ == "VERB".
CAUSAL_VERBS = {
    "cause",
    "trigger",
    "result",
    "spark",
    "provoke",
    "induce",
    "force",
    "prevent",
    "stop",
    "block",
    "prompt",
    "bring",
}
AGENT_CAUSAL_VERBS = {"cause", "trigger", "spark", "provoke", "induce"}
PHRASAL_HEADS = {"lead", "result", "stem", "contribute", "give"}
PHRASAL_DEPS = {"to", "in", "from", "rise"}
NOMINAL_CAUSES = {
    "reason",
    "cause",
    "result",
    "consequence",
    "effect",
    "impact",
    "aftermath",
    "outcome",
    "fallout",
}
MOTIVE_VERBS = {"demand", "protest", "oppose", "condemn", "support", "seek", "urge", "press"}
MOTIVE_PHRASES = ("in protest", "in support of")


def extract_causal_predicate_features(docs: list[Doc]) -> list[dict[str, float]]:
    """Extract POS-filtered causal verb, phrasal, nominal, passive-agent, and motive indicators.

    Args:
        docs: Parsed spaCy Doc objects for one dataset split.

    Returns:
        List of feature dicts aligned with the input docs.
    """
    rows: list[dict[str, float]] = []
    for doc in docs:
        words = doc_words(doc)
        causal_verb = any(t.pos_ == "VERB" and t.lemma_.lower() in CAUSAL_VERBS for t in words)
        phrasal_causal = any(
            t.pos_ == "VERB"
            and t.lemma_.lower() in PHRASAL_HEADS
            and any(c.dep_ in {"prep", "prt", "dobj"} and c.lower_ in PHRASAL_DEPS for c in t.children)
            for t in doc
        )
        nominal_cause = any(t.pos_ == "NOUN" and t.lemma_.lower() in NOMINAL_CAUSES for t in words)
        causal_agent = any(
            t.dep_ == "agent" and t.head.lemma_.lower() in AGENT_CAUSAL_VERBS for t in doc
        )
        # Corpus-adapted motive/purpose cues for protest news ("demanding...", "to protest...").
        motive_purpose = count_phrases(doc, MOTIVE_PHRASES, set()) > 0 or any(
            t.lemma_.lower() in MOTIVE_VERBS
            and (
                t.tag_ == "VBG"
                or t.dep_ in {"advcl", "xcomp"}
                or any(c.tag_ == "TO" for c in t.children)
            )
            for t in doc
        )
        rows.append(
            {
                "causal_verb": float(causal_verb),
                "phrasal_causal": float(phrasal_causal),
                "nominal_cause": float(nominal_cause),
                "causal_agent": float(causal_agent),
                "motive_purpose": float(motive_purpose),
            }
        )
    return rows
