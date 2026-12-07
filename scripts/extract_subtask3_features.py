import re

import spacy

from scripts.extract_features import EXTRACTORS
from src.dataset import FEATURES_DIR, read_split
from src.features.base import build_matrix, save_npz, scale_splits


def main():
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    families = list(EXTRACTORS)
    matrices, indices = {}, {}
    for split in ("train", "dev"):
        rows = read_split(split, "causality-identification")
        texts = [re.sub(r"</?e[01]>", "", row["text"]) for row in rows]
        docs = list(nlp.pipe(texts, batch_size=128))
        matrices[split], names, family_names = build_matrix(docs, families, EXTRACTORS)
        indices[split] = [row["index"] for row in rows]

    scaled = dict(zip(matrices, scale_splits(matrices["train"], matrices["dev"])))
    for split, matrix in scaled.items():
        save_npz(
            FEATURES_DIR / f"subtask3_{split}.npz", indices[split], matrix, names, family_names
        )
        print(split, matrix.shape)


if __name__ == "__main__":
    main()
