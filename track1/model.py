#!/usr/bin/env python3
"""High-level EvidenceFusion model combining encoder, fusion and classifier.

This module exposes `EvidenceFusionModel` which wires together the
`EvidenceEncoder`, a `Fusion` implementation and the `Classifier` head.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import nn

from track1.evidence_encoder import EvidenceEncoder
from track1.fusion import FusionBase, HMEFFusion
from track1.classifier import Classifier


class EvidenceFusionModel(nn.Module):
    def __init__(self, hidden_size: int = 768, num_labels: int = 5, fusion: Optional[FusionBase] = None):
        super().__init__()
        self.encoder = EvidenceEncoder(hidden_size=hidden_size)
        self.fusion = fusion if fusion is not None else HMEFFusion(hidden_size=hidden_size)
        self.classifier = Classifier(input_dim=hidden_size, num_labels=num_labels)

    def forward(self, claim_emb: torch.Tensor, evidence_inputs: Dict[str, torch.Tensor], labels: Optional[torch.Tensor] = None):
        """Forward pass.

        - `claim_emb`: (B, D) claim representation (pooled)
        - `evidence_inputs`: dict of modality token embeddings or pooled embeddings
        - `labels`: optional ground-truth labels
        """
        # encode evidence modalities (this function accepts either token embeddings or pooled vectors)
        encoded = self.encoder(
            text_embeddings=evidence_inputs.get("text"),
            table_embeddings=evidence_inputs.get("table"),
            figure_embeddings=evidence_inputs.get("figure"),
        )
        fused = self.fusion(claim_emb, encoded)
        out = self.classifier(fused, labels=labels)
        return out


__all__ = ["EvidenceFusionModel"]
"""Compatibility shim: re-export labels and dataset utilities."""

from track1.labels import TRACK1_LABELS, LABEL2ID, ID2LABEL
from track1.dataset import Track1SentenceDataset, collate_fn, load_jsonl, build_input_text, build_evidence_text

__all__ = [
    "TRACK1_LABELS",
    "LABEL2ID",
    "ID2LABEL",
    "Track1SentenceDataset",
    "collate_fn",
    "load_jsonl",
    "build_input_text",
    "build_evidence_text",
]
