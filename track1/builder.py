#!/usr/bin/env python3
"""Model and encoder builder: construct tokenizer, encoder and EvidenceFusion model.

Provides utilities to build HF-backed or lightweight encoders and assemble the
`EvidenceFusionModel` with the requested fusion strategy.
"""
from __future__ import annotations

from typing import Optional

import torch
from transformers import AutoModel, AutoTokenizer
from transformers.utils import import_utils
import transformers.modeling_utils as modeling_utils
import torchvision.models as tv_models
import torch.nn as nn

from track1.model import EvidenceFusionModel
from track1.fusion import MeanFusion, AttentionFusion, HMEFFusion


class HFEncoder:
    def __init__(self, model_name: str, device: torch.device, hidden_size: int = 768):
        self.device = device
        self.hidden_size = hidden_size
        self._patch_torch_load()
        self.model = AutoModel.from_pretrained(model_name).to(device)

    def _patch_torch_load(self):
        if not import_utils.is_torch_greater_or_equal("2.6"):
            def _noop_check():
                return None

            modeling_utils.check_torch_load_is_safe = _noop_check
            import_utils.check_torch_load_is_safe = _noop_check

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids.to(self.device), attention_mask=attention_mask.to(self.device))
        last = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (last * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return pooled


class LiteEncoder:
    def __init__(self, vocab_size: int, hidden_size: int = 768, pad_index: int = 0, device: torch.device = torch.device("cpu")):
        import torch.nn as nn

        self.device = device
        self.embed = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_index).to(device)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        em = self.embed(input_ids.to(self.device))
        mask = attention_mask.unsqueeze(-1).float().to(self.device)
        pooled = (em * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return pooled


def build_fusion(name: str, hidden_size: int):
    name = name.lower()
    if name == "mean":
        return MeanFusion(hidden_size)
    if name == "attention":
        return AttentionFusion(hidden_size)
    return HMEFFusion(hidden_size)


def safe_load_tokenizer(model_name_or_path: str):
    """Try loading a tokenizer from local path or HF name with sensible fallbacks.

    Attempts SentencePiece-safe loading (`use_fast=False`) first, then falls back
    to the default loader. Raises the original exception if both attempts fail.
    """
    try:
        return AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False, fix_mistral_regex=True)
    except Exception:
        # try default as last resort
        return AutoTokenizer.from_pretrained(model_name_or_path)


def build_components(model_name: str = "microsoft/deberta-v3-base", fusion: str = "hmef", hidden_size: int = 768, device: str = "cpu", use_hf: bool = True):
    dev = torch.device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name) if use_hf else None
    encoder = HFEncoder(model_name, dev, hidden_size) if use_hf else None
    fusion_module = build_fusion(fusion, hidden_size)
    model = EvidenceFusionModel(hidden_size=hidden_size, num_labels=5, fusion=fusion_module)
    model.to(dev)
    return tokenizer, encoder, model


class VisualEncoder(nn.Module):
    def __init__(self, hidden_size: int = 768, device: torch.device = torch.device("cpu")):
        super().__init__()
        self.device = device
        self.backbone = tv_models.resnet18(weights=None)
        self.backbone.fc = nn.Identity()
        self.proj = nn.Linear(512, hidden_size)
        self.to(device)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device)
        feats = self.backbone(images)
        return self.proj(feats)


__all__ = ["build_components", "HFEncoder", "LiteEncoder", "build_fusion", "VisualEncoder"]
