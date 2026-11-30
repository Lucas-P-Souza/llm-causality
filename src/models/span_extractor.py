"""Hybrid token-level BIO span extractor following Figure 1 of the project proposal."""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel
from transformers.modeling_outputs import TokenClassifierOutput

from src.tasks.subtask2_dataset import IGNORE_INDEX

PROJECTION_SIZE = 1024
NUM_LABELS = 3


class SpanExtractor(nn.Module):
    """LLM-only or hybrid token-level classifier for Sub-Task 2 BIO span extraction."""

    def __init__(
        self,
        model_name: str,
        num_labels: int = NUM_LABELS,
        dropout: float = 0.1,
        num_features: int = 0,
        encoder: nn.Module | None = None,
    ) -> None:
        """Build encoder, 1024-dim projections, MLP head, and optional zero-init feature projection.

        Args:
            model_name: Hugging Face model identifier (ignored if encoder is provided).
            num_labels: Number of token tags (3 for O/B/I).
            dropout: Dropout probability before the MLP classifier.
            num_features: Token-level linguistic feature dimension (0 for LLM-only).
            encoder: Optional pre-built encoder module (useful for offline unit tests).
        """
        super().__init__()
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(model_name)
        self.hidden_size = int(self.encoder.config.hidden_size)
        self.llm_projection = nn.Linear(self.hidden_size, PROJECTION_SIZE)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(PROJECTION_SIZE, 512),
            nn.GELU(),
            nn.Linear(512, num_labels),
        )
        # Initialize feature_projection after classifier and zero-init so hybrid starts paired with LLM-only.
        self.feature_projection = (
            nn.Linear(num_features, PROJECTION_SIZE) if num_features else None
        )
        if self.feature_projection is not None:
            nn.init.zeros_(self.feature_projection.weight)
            nn.init.zeros_(self.feature_projection.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        features: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> TokenClassifierOutput:
        """Compute token-level BIO logits and optional cross-entropy loss.

        Args:
            input_ids: Token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).
            features: Optional aligned token features of shape (B, L, num_features).
            labels: Optional BIO label IDs of shape (B, L) with -100 on ignored positions.

        Returns:
            TokenClassifierOutput containing optional loss and logits of shape (B, L, num_labels).
        """
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # Project in fp32 even when encoder runs under bf16 autocast.
        fused = self.llm_projection(hidden.float())
        if self.feature_projection is not None:
            if features is None:
                raise ValueError("features tensor is required when num_features > 0.")
            fused = fused + self.feature_projection(features.float())

        logits = self.classifier(fused)
        loss: torch.Tensor | None = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=IGNORE_INDEX,
            )
        return TokenClassifierOutput(loss=loss, logits=logits)
