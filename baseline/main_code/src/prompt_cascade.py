"""Prompts for P3 cascade verification and reflection."""

from __future__ import annotations

from .labels import TRACK1_LABELS
from .prompt import format_evidence_block

SYSTEM_YESNO = """You are a scientific claim verification judge.
Answer with exactly one word: YES or NO.
Base your judgment ONLY on the provided evidence, not outside knowledge.
For follow-up questions about specific error types, answer YES only if the issue is clearly present."""

SYSTEM_STAGE1 = """You are a scientific claim verification judge.
Answer with exactly one word: YES or NO.
Base your judgment ONLY on the provided evidence, not outside knowledge.
Answer YES if the sentence is largely supported by the evidence, even if minor details differ.
Answer NO only when the sentence clearly adds unsupported claims or conflicts with the evidence."""

NEGATIVE_STEPS: list[tuple[str, str]] = [
    (
        "Contradiction",
        "Does the sentence directly contradict or conflict with the evidence "
        "(e.g., opposite findings, wrong numbers, or claims negated by the evidence)?",
    ),
    (
        "Scope Overgeneralization",
        "Does the sentence clearly generalize or extrapolate beyond the scope supported by the evidence "
        "(e.g., claiming results hold broadly when evidence is limited)?",
    ),
    (
        "Unsupported Entity",
        "Does the sentence clearly mention datasets, metrics, model names, figures, or other entities "
        "not supported or absent from the evidence?",
    ),
    (
        "Unsupported Causal Mechanistic",
        "Does the sentence clearly introduce causal, mechanistic, or explanatory claims "
        "that the evidence does not establish?",
    ),
]


SYSTEM_REFLECT = f"""You are a scientific claim verification critic.
Review the initial label given a claim sentence and evidence.
Output ONLY the corrected final label (one of):
{chr(10).join('- ' + lb for lb in TRACK1_LABELS)}
No explanation."""


def build_verification_context(
    claim_text: str,
    sentence: str,
    evidence_docs: list,
) -> str:
    return f"""Claim context:
{claim_text}

Sentence to verify:
{sentence}

Evidence:
{format_evidence_block(evidence_docs)}"""


def stage1_supported_prompt(context: str) -> str:
    return f"""{context}

Question: Is the sentence largely supported by the evidence above (no clear unsupported or conflicting claims)?
Answer YES or NO only."""


def negative_step_prompt(context: str, question: str) -> str:
    return f"""{context}

Question: {question}
Answer YES or NO only."""


def reflection_prompt(context: str, initial_label: str) -> str:
    return f"""{context}

Initial label: {initial_label}

Carefully re-check. Does the evidence truly justify this label?
If not, pick the best label from the official set.
Output ONLY the final label name."""
