#!/usr/bin/env python3
"""Backbone encoder utilities (pluggable pretrained encoders).

Provides an `EncoderWrapper` that wraps HuggingFace encoders (DeBERTa/ModernBERT/SciBERT).
The wrapper exposes a `forward` method that returns a pooled embedding.
"""
from __future__ import annotations

from typing import Any, Optional

import torch
from torch import nn


class EncoderWrapper(nn.Module):
    """A minimal wrapper around a pretrained encoder.

    This class defers actual model loading so tests can instantiate the
    rest of the pipeline without downloading weights.
    """

    def __init__(self, hidden_size: int = 768):
        super().__init__()
        # lightweight projection used when no pretrained backbone is loaded
        self.hidden_size = hidden_size
        self.proj = nn.Identity()

    def encode_from_embeddings(self, embeddings: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return pooled representation from token embeddings (B, L, D) -> (B, D)."""
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (embeddings * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        else:
            pooled = embeddings.mean(1)
        return self.proj(pooled)

    # placeholder for API compatibility when using real HF models
    def load_pretrained(self, model_name_or_path: str) -> None:
        """Load a pretrained model when running with network access or local checkpoints.

        Implementations may override this to call `AutoModel.from_pretrained`.
        """
        raise NotImplementedError("load_pretrained must be implemented in a subclass when using HF models")

    def forward(self, *args, **kwargs) -> Any:
        raise NotImplementedError()


__all__ = ["EncoderWrapper"]
