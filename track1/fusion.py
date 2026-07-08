#!/usr/bin/env python3
"""Fusion module: provides Mean, Attention and HMEF fusion strategies.

Each fusion implements a common interface: takes modality tensors and returns
an evidence-aware claim representation.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn


class FusionBase(nn.Module):
    """Abstract fusion base class."""

    def __init__(self, hidden_size: int = 768):
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, claim_rep: torch.Tensor, evidence: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Fuse claim representation with evidence dict -> fused_rep (B, D)."""
        raise NotImplementedError()


class MeanFusion(FusionBase):
    """Simple mean pooling across available modalities."""

    def forward(self, claim_rep: torch.Tensor, evidence: Dict[str, torch.Tensor]) -> torch.Tensor:
        # gather modality means
        parts = []
        for key, tensor in evidence.items():
            # tensor expected shape (B, M, D) or (B, D)
            if tensor.dim() == 3:
                parts.append(tensor.mean(1))
            else:
                parts.append(tensor)
        if parts:
            stacked = torch.stack(parts, dim=1).mean(1)
            return stacked
        return claim_rep


class AttentionFusion(FusionBase):
    """Attention-based fusion over modality vectors."""

    def __init__(self, hidden_size: int = 768):
        super().__init__(hidden_size)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads=8, batch_first=True)
        self.project = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, claim_rep: torch.Tensor, evidence: Dict[str, torch.Tensor]) -> torch.Tensor:
        # concat modality vectors to sequence
        seqs = []
        for tensor in evidence.values():
            if tensor.dim() == 3:
                seqs.append(tensor.mean(1))
            else:
                seqs.append(tensor)
        if not seqs:
            return claim_rep
        seq = torch.stack(seqs, dim=1)  # (B, M, D)
        # use claim as query
        q = claim_rep.unsqueeze(1)  # (B, 1, D)
        attn_out, _ = self.attn(q, seq, seq)
        fused = torch.cat([claim_rep, attn_out.squeeze(1)], dim=-1)
        return torch.tanh(self.project(fused))


class HMEFFusion(FusionBase):
    """Hierarchical Multi-Evidence Fusion (HMEF).

    Steps:
    1. Modality-level encoding -> modality vectors
    2. Modality attention to produce evidence memory
    3. Cross-attention between claim and evidence memory
    4. Final projection
    """

    def __init__(self, hidden_size: int = 768, num_heads: int = 8):
        super().__init__(hidden_size)
        self.modality_attn = nn.MultiheadAttention(hidden_size, num_heads=num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads=num_heads, batch_first=True)
        self.dropout = nn.Dropout(0.1)
        self.project = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size))

    def forward(self, claim_rep: torch.Tensor, evidence: Dict[str, torch.Tensor]) -> torch.Tensor:
        # evidence values are (B, M, D) or (B, D)
        modality_seqs = []
        for v in evidence.values():
            if v.dim() == 3:
                # mean across items to get a single vector per modality per batch
                modality_seqs.append(v.mean(1))
            else:
                modality_seqs.append(v)
        if not modality_seqs:
            return claim_rep
        # stack to (B, K, D)
        stacked = torch.stack(modality_seqs, dim=1)
        # modality-level self-attention to produce evidence memory
        mem, _ = self.modality_attn(stacked, stacked, stacked)
        mem = self.dropout(mem)
        # cross-attention: claim queries memory
        q = claim_rep.unsqueeze(1)
        attn_out, _ = self.cross_attn(q, mem, mem)
        attn_out = attn_out.squeeze(1)
        fused = torch.cat([claim_rep, attn_out], dim=-1)
        return self.project(fused)


__all__ = ["FusionBase", "MeanFusion", "AttentionFusion", "HMEFFusion"]
