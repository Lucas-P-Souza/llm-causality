"""Dataset, BIO span alignment, and dynamic collator for Sub-Task 2."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.features.base import read_jsonl

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
MAX_LENGTH = 256
LABEL_O = 0
LABEL_B = 1
LABEL_I = 2
IGNORE_INDEX = -100


def resolve_overlapping_spans(
    spans: Sequence[Sequence[int]],
    prefer: str = "inner",
) -> list[tuple[int, int]]:
    """Resolve overlapping character spans into non-overlapping spans for BIO tagging.

    Args:
        spans: List of [char_start, char_end] intervals.
        prefer: 'inner' keeps shorter atomic spans first; 'outer' keeps longer spans first.

    Returns:
        Sorted list of non-overlapping (char_start, char_end) tuples.
    """
    if prefer not in {"inner", "outer"}:
        raise ValueError(f"Unsupported overlap preference: {prefer}")
    ordered = sorted(
        ((int(s[0]), int(s[1])) for s in spans if int(s[1]) > int(s[0])),
        key=lambda span: (span[1] - span[0], span[0]) if prefer == "inner" else (-(span[1] - span[0]), span[0]),
    )
    kept: list[tuple[int, int]] = []
    for start, end in ordered:
        if all(end <= k_start or start >= k_end for k_start, k_end in kept):
            kept.append((start, end))
    return sorted(kept)


def spans_to_bio(
    offsets: Sequence[tuple[int, int]],
    spans: Sequence[Sequence[int]],
    prefer: str = "inner",
) -> list[int]:
    """Convert character spans into token-level BIO label IDs aligned with tokenizer offsets.

    Args:
        offsets: Sequence of (char_start, char_end) offsets per tokenizer token.
        spans: Raw [char_start, char_end] entity spans from the dataset.
        prefer: Overlap resolution strategy ('inner' or 'outer').

    Returns:
        List of label IDs (O=0, B=1, I=2, special tokens=-100) aligned with offsets.
    """
    resolved = resolve_overlapping_spans(spans, prefer=prefer)
    labels: list[int] = []
    started_spans: set[int] = set()
    for tok_start, tok_end in offsets:
        # Special tokens (<s>, </s>, padding) have zero-width offsets and are ignored in loss.
        if tok_start == tok_end:
            labels.append(IGNORE_INDEX)
            continue
        matched_idx: int | None = None
        for idx, (s_start, s_end) in enumerate(resolved):
            if tok_end > s_start and tok_start < s_end:
                matched_idx = idx
                break
        if matched_idx is None:
            labels.append(LABEL_O)
        elif matched_idx not in started_spans:
            started_spans.add(matched_idx)
            labels.append(LABEL_B)
        else:
            labels.append(LABEL_I)
    return labels


def bio_to_spans(
    offsets: Sequence[tuple[int, int]],
    tags: Sequence[int],
) -> list[list[int]]:
    """Decode token-level BIO predictions back into [char_start, char_end] intervals.

    Args:
        offsets: Sequence of (char_start, char_end) offsets per tokenizer token.
        tags: Predicted BIO tag IDs (0=O, 1=B, 2=I) aligned with offsets.

    Returns:
        List of decoded [char_start, char_end] character spans.
    """
    spans: list[list[int]] = []
    cur_start: int | None = None
    cur_end: int | None = None

    for (tok_start, tok_end), tag in zip(offsets, tags):
        if tok_start == tok_end:
            if cur_start is not None and cur_end is not None:
                spans.append([cur_start, cur_end])
                cur_start, cur_end = None, None
            continue
        if tag == LABEL_B:
            if cur_start is not None and cur_end is not None:
                spans.append([cur_start, cur_end])
            cur_start, cur_end = int(tok_start), int(tok_end)
        elif tag == LABEL_I:
            if cur_start is None:
                cur_start, cur_end = int(tok_start), int(tok_end)
            else:
                cur_end = int(tok_end)
        else:
            if cur_start is not None and cur_end is not None:
                spans.append([cur_start, cur_end])
                cur_start, cur_end = None, None

    if cur_start is not None and cur_end is not None:
        spans.append([cur_start, cur_end])
    return spans


def align_token_features(
    offsets: Sequence[tuple[int, int]],
    spacy_spans: np.ndarray,
    spacy_feats: np.ndarray,
) -> np.ndarray:
    """Align spaCy word-level features to Hugging Face subword tokenizer offsets.

    Args:
        offsets: Sequence of (char_start, char_end) pairs from the fast tokenizer.
        spacy_spans: Array of shape (T_spacy, 2) with spaCy token character spans.
        spacy_feats: Array of shape (T_spacy, m) with scaled spaCy token features.

    Returns:
        Float32 array of shape (len(offsets), m) aligned with subword tokens.
    """
    num_features = spacy_feats.shape[1]
    aligned = np.zeros((len(offsets), num_features), dtype=np.float32)
    if len(spacy_spans) == 0:
        return aligned

    for tok_idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_start == tok_end:
            continue
        best_idx = -1
        best_overlap = 0
        for sp_idx, (sp_start, sp_end) in enumerate(spacy_spans):
            overlap = min(tok_end, int(sp_end)) - max(tok_start, int(sp_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = sp_idx
        if best_idx >= 0:
            aligned[tok_idx] = spacy_feats[best_idx]
    return aligned


def load_subtask2_features(
    npz_path: str | Path,
    families: Sequence[str],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    """Load packed token-level features from a Sub-Task 2 .npz cache filtered by families.

    Args:
        npz_path: Path to features_cache/subtask2_<split>.npz.
        families: Family names to keep.

    Returns:
        Tuple of (mapping from index to (char_spans, X_slice), num_selected_features).
    """
    data = np.load(npz_path, allow_pickle=False)
    mask = np.isin(data["family_names"], list(families))
    if not mask.any():
        raise ValueError(f"No token features matched families: {list(families)}")

    X = data["X"][:, mask].astype(np.float32)
    char_spans = data["char_spans"]
    offsets = data["doc_offsets"]
    indices = data["indices"]

    idx_to_tokens: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pos, idx in enumerate(indices):
        start, end = int(offsets[pos]), int(offsets[pos + 1])
        idx_to_tokens[str(idx)] = (char_spans[start:end], X[start:end])
    return idx_to_tokens, int(X.shape[1])


class SubTask2Dataset(Dataset):
    """PyTorch Dataset for Sub-Task 2 token-level BIO span extraction."""

    def __init__(
        self,
        split: str,
        tokenizer: Any,
        families: Sequence[str] = (),
        features_dir: str | Path = "features_cache",
        max_length: int = MAX_LENGTH,
        overlap_prefer: str = "inner",
        data_dir: str | Path = DATA_DIR,
    ) -> None:
        """Tokenize Sub-Task 2 split, align BIO labels, and optionally attach token features.

        Args:
            split: Dataset split name ('train' or 'dev').
            tokenizer: Hugging Face fast tokenizer supporting return_offsets_mapping.
            families: Linguistic feature families to attach (empty for LLM-only).
            features_dir: Directory containing subtask2_<split>.npz caches.
            max_length: Maximum tokenizer sequence length.
            overlap_prefer: Strategy for overlapping spans ('inner' or 'outer').
            data_dir: Directory containing CCNC JSONL files.
        """
        self.rows = read_jsonl(Path(data_dir) / f"causal-candidate-extraction-{split}.jsonl")
        encodings = tokenizer(
            [row["text"] for row in self.rows],
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        self.input_ids: list[list[int]] = encodings["input_ids"]
        self.attention_mask: list[list[int]] = encodings["attention_mask"]
        self.offsets: list[list[tuple[int, int]]] = [
            [(int(s), int(e)) for s, e in seq] for seq in encodings["offset_mapping"]
        ]
        self.labels: list[list[int]] = [
            spans_to_bio(off, row["entity"], prefer=overlap_prefer)
            for off, row in zip(self.offsets, self.rows)
        ]

        self.num_features = 0
        self.features: list[np.ndarray] | None = None
        if families:
            npz_path = Path(features_dir) / f"subtask2_{split}.npz"
            idx_to_tokens, self.num_features = load_subtask2_features(npz_path, families)
            dataset_indices = {str(row["index"]) for row in self.rows}
            if dataset_indices != set(idx_to_tokens):
                raise ValueError(f"Index mismatch between {split} JSONL and {npz_path}")
            self.features = [
                align_token_features(off, *idx_to_tokens[str(row["index"])])
                for off, row in zip(self.offsets, self.rows)
            ]

    def __len__(self) -> int:
        """Return number of sentences in the split."""
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return tokenized inputs, BIO labels, and optional aligned token features."""
        item: dict[str, Any] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }
        if self.features is not None:
            item["features"] = self.features[idx]
        return item


class SubTask2Collator:
    """Dynamic batch collator padding token sequences, BIO labels, and token features."""

    def __init__(self, pad_token_id: int) -> None:
        """Store tokenizer pad_token_id for input_ids padding."""
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Pad a list of dataset items into rectangular PyTorch tensors."""
        max_len = max(len(item["input_ids"]) for item in batch)
        batch_size = len(batch)

        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        labels = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=torch.long)

        has_features = "features" in batch[0]
        features: torch.Tensor | None = None
        if has_features:
            num_features = batch[0]["features"].shape[1]
            features = torch.zeros((batch_size, max_len, num_features), dtype=torch.float32)

        for row_idx, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[row_idx, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[row_idx, :seq_len] = torch.tensor(
                item["attention_mask"], dtype=torch.long
            )
            labels[row_idx, :seq_len] = torch.tensor(item["labels"], dtype=torch.long)
            if features is not None:
                features[row_idx, :seq_len] = torch.from_numpy(item["features"])

        result: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if features is not None:
            result["features"] = features
        return result
