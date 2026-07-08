#!/usr/bin/env python3
"""Evidence encoder: encodes text/table/figure captions into embeddings.

This module provides `EvidenceEncoder` which is backend-agnostic and
produces modality-specific embeddings for downstream fusion.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import torch
from torch import nn

from track1.backbone import EncoderWrapper


class EvidenceEncoder(nn.Module):
    """Encode multiple evidence modalities independently.

    - text_evidence: list[str]
    - table_caption: list[str]
    - figure_caption: list[str]

    For flexibility the encoder accepts precomputed token embeddings or uses
    a backend EncoderWrapper to encode token embeddings when present.
    """

    def __init__(self, hidden_size: int = 768):
        super().__init__()
        self.hidden_size = hidden_size
        # independent modality encoders (identity/projection layers)
        self.text_proj = nn.Linear(hidden_size, hidden_size)
        self.table_proj = nn.Linear(hidden_size, hidden_size)
        self.figure_proj = nn.Linear(hidden_size, hidden_size)
        # a lightweight backbone placeholder (can be swapped with HF model)
        self.backbone = EncoderWrapper(hidden_size=hidden_size)

    def encode_list(self, embeddings_list: Iterable[torch.Tensor], attention_masks: Optional[Iterable[torch.Tensor]] = None, proj: Optional[nn.Module] = None) -> torch.Tensor:
        """Encode a list of token-embedding tensors into a (N, D) tensor.

        embeddings_list: iterable of (B, L, D) or (L, D) tensors.
        Returns a tensor (B, N, D) or (N, D) depending on input shapes.
        """
        reps = []
        for i, emb in enumerate(embeddings_list):
            # if emb is 2D assume (L, D) -> add batch dim
            if emb.dim() == 2:
                emb = emb.unsqueeze(0)
                am = None
            else:
                am = None
            pooled = self.backbone.encode_from_embeddings(emb, am)  # (B, D)
            reps.append(pooled)
        if reps:
            stacked = torch.cat(reps, dim=0)
        else:
            stacked = torch.empty(0, self.hidden_size, device=self.text_proj.weight.device)
        return stacked

    def forward(self, text_embeddings: Optional[torch.Tensor] = None, table_embeddings: Optional[torch.Tensor] = None, figure_embeddings: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Accept token embeddings for each modality and return pooled vectors.

        Each input can be None or a tensor shaped (B, L, D) or (N, L, D).
        Output keys: `text`, `table`, `figure` each mapped to (B, M, D) tensors where M is number of items.
        """
        out: Dict[str, torch.Tensor] = {}
        # For simplicity handle the common case: single item per modality per batch
        bs = None
        if text_embeddings is not None:
            if text_embeddings.dim() == 3:
                bs = text_embeddings.size(0)
                text_pooled = self.backbone.encode_from_embeddings(text_embeddings)
            else:
                # assume list-like (N, L, D) -> treat as N examples
                text_pooled = self.encode_list(text_embeddings)
            out["text"] = self.text_proj(text_pooled)
        if table_embeddings is not None:
            if table_embeddings.dim() == 3:
                table_pooled = self.backbone.encode_from_embeddings(table_embeddings)
            else:
                table_pooled = self.encode_list(table_embeddings)
            out["table"] = self.table_proj(table_pooled)
        if figure_embeddings is not None:
            if figure_embeddings.dim() == 3:
                figure_pooled = self.backbone.encode_from_embeddings(figure_embeddings)
            elif figure_embeddings.dim() == 2:
                # already pooled visual features (B, D)
                figure_pooled = figure_embeddings
            else:
                figure_pooled = self.encode_list(figure_embeddings)
            # ensure shape (B, M, D) -- if pooled is (B, D) -> unsqueeze
            if figure_pooled.dim() == 2:
                figure_pooled = figure_pooled.unsqueeze(1)
            out["figure"] = self.figure_proj(figure_pooled)
        return out


__all__ = ["EvidenceEncoder"]
