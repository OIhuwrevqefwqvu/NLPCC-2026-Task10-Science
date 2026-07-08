"""Prompt templates aligned with GUIDELINES Track 1."""

from __future__ import annotations

import json
import re
from typing import Any

from .labels import DEFAULT_NEGATIVE, TRACK1_LABELS

LABELS_BLOCK = "\n".join(f"- {label}" for label in TRACK1_LABELS)

SYSTEM_PROMPT_RECORD = f"""You are a scientific claim verification system for Track 1.
Given a claim paragraph, its sentences, and retrieved evidence, assign exactly one label per sentence.

Allowed labels:
{LABELS_BLOCK}

Return ONLY valid JSON with shape: {{"labels": ["Supported", "..."]}}
The labels array length must equal the number of sentences, in order.
No markdown, no explanation, no extra keys."""

SYSTEM_PROMPT_SENTENCE = f"""You are a scientific claim verification system for Track 1.
Given one claim sentence and retrieved evidence captions, assign exactly one label.

Allowed labels:
{LABELS_BLOCK}

Output ONLY the label name, nothing else."""


def select_evidence_for_record(
    all_docs: list,
    retrieved_docs: list,
) -> list:
    """Always keep text evidence; add BM25-retrieved captions."""
    seen: set[str] = set()
    selected = []
    for doc in all_docs:
        if doc.source_type == "text" and doc.doc_id not in seen:
            seen.add(doc.doc_id)
            selected.append(doc)
    for doc in retrieved_docs:
        if doc.doc_id not in seen:
            seen.add(doc.doc_id)
            selected.append(doc)
    return selected


def format_evidence_block(docs: list) -> str:
    if not docs:
        return "(No evidence available.)"
    parts = []
    for i, doc in enumerate(docs, 1):
        parts.append(f"[Evidence {i} | {doc.source_type}]\n{doc.text}")
    return "\n\n".join(parts)


def build_record_prompt(
    claim_text: str,
    sentences: list[str],
    evidence_docs: list,
) -> str:
    sentences_json = json.dumps(
        [{"index": i, "sentence": s} for i, s in enumerate(sentences, 1)],
        ensure_ascii=False,
        indent=2,
    )
    return f"""Classify each sentence using the evidence below.

Claim paragraph:
{claim_text}

Sentences ({len(sentences)} total):
{sentences_json}

Retrieved evidence:
{format_evidence_block(evidence_docs)}

Return JSON: {{"labels": [...]}} with exactly {len(sentences)} labels."""


def build_sentence_prompt(
    claim_text: str,
    sentence: str,
    evidence_docs: list,
) -> str:
    return f"""Claim context:
{claim_text}

Sentence to verify:
{sentence}

Retrieved evidence:
{format_evidence_block(evidence_docs)}

Label:"""


def extract_json_labels(text: str, num_sentences: int) -> list[str]:
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        stripped = fence.group(1)
    else:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start != -1 and end > start:
            stripped = stripped[start : end + 1]
    obj = json.loads(stripped)
    labels = obj.get("labels")
    if not isinstance(labels, list) or len(labels) != num_sentences:
        raise ValueError(
            f"expected labels list of length {num_sentences}, got {labels!r}"
        )
    return [validate_label(lb) for lb in labels]


def validate_label(label: Any) -> str:
    if isinstance(label, str) and label in TRACK1_LABELS:
        return label
    if isinstance(label, str):
        normalized = label.strip()
        for allowed in TRACK1_LABELS:
            if allowed.lower() == normalized.lower():
                return allowed
    print(f"[prompt] invalid label={label!r}; fallback={DEFAULT_NEGATIVE}")
    return DEFAULT_NEGATIVE


def parse_single_label(response: str) -> str:
    text = response.strip()
    for label in TRACK1_LABELS:
        if label.lower() in text.lower():
            return label
    print(f"[prompt] unparseable response={text!r}; fallback={DEFAULT_NEGATIVE}")
    return DEFAULT_NEGATIVE
