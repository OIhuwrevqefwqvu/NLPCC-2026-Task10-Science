#!/usr/bin/env python3
"""Track1 label definitions and mappings."""

TRACK1_LABELS = [
    "Supported",
    "Unsupported Causal Mechanistic",
    "Unsupported Entity",
    "Scope Overgeneralization",
    "Contradiction",
]

LABEL2ID = {label: index for index, label in enumerate(TRACK1_LABELS)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}

__all__ = ["TRACK1_LABELS", "LABEL2ID", "ID2LABEL"]
