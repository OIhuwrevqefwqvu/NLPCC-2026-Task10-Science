"""Chat-format SFT prompts aligned with E5 flat sentence classifier."""

from __future__ import annotations

from typing import Any

from src.prompt import SYSTEM_PROMPT_SENTENCE, build_sentence_prompt, format_evidence_block

# One-line supervision hints for E8 v2 short-reasoning SFT (template, not oracle CoT).
SHORT_REASON_BY_LABEL: dict[str, str] = {
    "Supported": "The retrieved evidence is consistent with the sentence.",
    "Contradiction": "The retrieved evidence contradicts the sentence.",
    "Unsupported Entity": "The evidence does not verify the entities or facts in the sentence.",
    "Scope Overgeneralization": "The sentence generalizes beyond what the evidence supports.",
    "Unsupported Causal Mechanistic": (
        "The evidence does not support the causal or mechanistic claim."
    ),
}


def format_short_assistant(label: str) -> str:
    """E8 v2: brief reason + label (two lines, easy to parse at inference)."""
    reason = SHORT_REASON_BY_LABEL.get(label, "Review the evidence carefully.")
    return f"Reason: {reason}\nLabel: {label}"


def build_sft_messages(
    claim_text: str,
    sentence: str,
    evidence_docs: list[Any],
    label: str,
    *,
    short_reason: bool = False,
) -> list[dict[str, str]]:
    """Return OpenAI-style messages for TRL SFTTrainer."""
    user_content = build_sentence_prompt(claim_text, sentence, evidence_docs)
    assistant = format_short_assistant(label) if short_reason else label
    return [
        {"role": "system", "content": SYSTEM_PROMPT_SENTENCE},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant},
    ]


def parse_short_label(response: str) -> str:
    """Parse E8 v2 ``Reason: ...\\nLabel: X`` or fall back to substring match."""
    from src.prompt import parse_single_label

    text = response.strip()
    for line in text.splitlines():
        line = line.strip()
        if line.lower().startswith("label:"):
            return parse_single_label(line.split(":", 1)[1])
    return parse_single_label(text)
