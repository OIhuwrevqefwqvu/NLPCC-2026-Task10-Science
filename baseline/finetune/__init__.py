"""Branch B: LoRA instruction tuning scaffold for Track 1."""

from .labels import pick_training_label
from .prompts import build_sft_messages

__all__ = ["build_sft_messages", "pick_training_label"]
