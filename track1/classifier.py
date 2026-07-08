#!/usr/bin/env python3
"""Classifier head for EvidenceFusion.

Simple MLP classifier producing logits for the target labels.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class Classifier(nn.Module):
    def __init__(self, input_dim: int = 768, hidden_dim: int = 512, num_labels: int = 5, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None):
        logits = self.net(x)
        loss = None
        if labels is not None:
            loss_f = nn.CrossEntropyLoss()
            loss = loss_f(logits, labels)
        return type("O", (), {"loss": loss, "logits": logits})


__all__ = ["Classifier"]
