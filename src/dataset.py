import re
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FEATURES_DIR = Path(__file__).resolve().parent.parent / "features_cache"
MAX_LENGTH = 256
FEATURE_PREFIX = {"causality-detection": "subtask1", "causality-identification": "subtask3"}


def read_split(split, task="causality-detection"):
    path = DATA_DIR / f"{task}-{split}.jsonl"
    return pd.read_json(path, lines=True).to_dict("records")


def load_features(split, families, indices, features_dir=FEATURES_DIR, prefix="subtask1"):
    data = np.load(Path(features_dir) / f"{prefix}_{split}.npz", allow_pickle=False)
    unknown = set(families) - set(data["family_names"])
    if unknown:
        raise ValueError(f"unknown feature families: {sorted(unknown)}")
    columns = np.isin(data["family_names"], families)
    by_index = dict(zip(data["indices"], data["X"][:, columns]))
    return np.stack([by_index[index] for index in indices]).astype(np.float32)


class CausalityDataset(Dataset):
    def __init__(
        self,
        split,
        tokenizer,
        families=(),
        features_dir=FEATURES_DIR,
        max_length=MAX_LENGTH,
        task="causality-detection",
        space_after_markers=False,
    ):
        self.rows = read_split(split, task)
        texts = [row["text"] for row in self.rows]
        if space_after_markers:
            texts = [re.sub(r"(<e[01]>)\s*", r"\1 ", text) for text in texts]
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length)
        self.features = (
            load_features(
                split, families, [row["index"] for row in self.rows], features_dir, FEATURE_PREFIX[task]
            )
            if families
            else None
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        item = {
            "label": self.rows[i]["label"],
            "input_ids": self.encodings["input_ids"][i],
            "attention_mask": self.encodings["attention_mask"][i],
        }
        if self.features is not None:
            item["features"] = self.features[i].tolist()
        return item

