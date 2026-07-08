"""E11: Guideline probe SFT prompts (binary violated / not_violated)."""

from __future__ import annotations

from typing import Any

from src.grace.probes import PROBE_IDS, PROBE_SYSTEM, ProbeId, build_probe_prompt
from src.prompt import format_evidence_block

VERDICTS = ("violated", "not_violated")


def probe_verdict_from_gold(gold_types: list[str], probe_id: ProbeId) -> str:
    """Map multi-label gold to binary probe target."""
    from src.grace.probes import PROBE_TO_LABEL

    label = PROBE_TO_LABEL[probe_id]
    return "violated" if label in gold_types else "not_violated"


def build_probe_sft_messages(
    probe_id: ProbeId,
    claim_text: str,
    sentence: str,
    evidence_docs: list[Any],
    verdict: str,
) -> list[dict[str, str]]:
    """Chat-format SFT sample for one guideline probe."""
    if verdict not in VERDICTS:
        raise ValueError(f"invalid verdict={verdict!r}")
    system = PROBE_SYSTEM[probe_id].split("Return ONLY JSON")[0].strip()
    system += (
        "\n\nFor this fine-tuned probe, respond with exactly one token on the last line:\n"
        "Verdict: violated\n"
        "or\n"
        "Verdict: not_violated"
    )
    user = build_probe_prompt(probe_id, claim_text, sentence, evidence_docs)
    assistant = f"Verdict: {verdict}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


def parse_probe_verdict(response: str) -> str:
    """Parse model output -> violated | not_violated (default not_violated)."""
    text = response.strip()
    lower = text.lower()
    for line in reversed(text.splitlines()):
        line_l = line.strip().lower()
        if "verdict:" in line_l:
            tail = line_l.split("verdict:", 1)[1].strip()
            if "not_violated" in tail or "not violated" in tail:
                return "not_violated"
            if "violated" in tail:
                return "violated"
    if "not_violated" in lower or "not violated" in lower:
        return "not_violated"
    if "violated" in lower:
        return "violated"
    # Conservative default for PEM
    return "not_violated"


def probe_ids_for_training() -> tuple[ProbeId, ...]:
    return PROBE_IDS
