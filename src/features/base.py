import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

FAMILY_NAMES = (
    "style",
    "discourse",
    "causal_connectives",
    "causal_predicates",
    "syntax",
)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def build_matrix(docs, families, extractors):
    blocks = []
    feature_names = []
    family_names = []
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


def scale_splits(X_train, X_dev):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_dev_scaled = scaler.transform(X_dev).astype(np.float32)
    return X_train_scaled, X_dev_scaled


def save_npz(path, indices, X, feature_names, family_names):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        indices=np.array(indices, dtype=str),
        X=X.astype(np.float32),
        feature_names=np.array(feature_names, dtype=str),
        family_names=np.array(family_names, dtype=str),
    )
