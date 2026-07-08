"""Gold label selection for LoRA SFT (multi-label → single training target)."""

from __future__ import annotations

from src.labels import DEFAULT_NEGATIVE, TRACK1_LABELS

# Match agentic / eval: worst negative wins when multiple gold types exist.
_LABEL_PRIORITY = {
    "Contradiction": 4,
    "Unsupported Entity": 3,
    "Scope Overgeneralization": 2,
    "Unsupported Causal Mechanistic": 1,
    "Supported": 0,
}


def pick_training_label(types: list[str]) -> str:
    """Pick one label for SFT from possibly multi-label gold."""
    valid = [t for t in types if t in TRACK1_LABELS]
    if not valid:
        return DEFAULT_NEGATIVE
    if len(valid) == 1:
        return valid[0]
    return max(valid, key=lambda lb: _LABEL_PRIORITY.get(lb, 0))
