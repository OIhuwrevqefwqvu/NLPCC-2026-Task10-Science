"""GRACE probe definitions and prompt templates."""

from __future__ import annotations

from ..labels import TRACK1_LABELS
from ..prompt import format_evidence_block

ProbeId = str  # ENT | SCO | CAU | CON

PROBE_IDS: tuple[ProbeId, ...] = ("ENT", "SCO", "CAU", "CON")

PROBE_TO_LABEL: dict[ProbeId, str] = {
    "ENT": "Unsupported Entity",
    "SCO": "Scope Overgeneralization",
    "CAU": "Unsupported Causal Mechanistic",
    "CON": "Contradiction",
}

LABEL_TO_PROBE: dict[str, ProbeId] = {v: k for k, v in PROBE_TO_LABEL.items()}

PROBE_PRIORITY: tuple[ProbeId, ...] = ("CON", "ENT", "CAU", "SCO")

GUIDELINE_SUMMARIES = """
- ENT (Unsupported Entity): sentence mentions datasets, metrics, model variants,
  baselines, table/figure IDs, or other scientific entities not supported by evidence
- SCO (Scope Overgeneralization): sentence extends scope beyond evidence
  (all/every/always/significantly/best/across all tables or datasets)
- CAU (Unsupported Causal Mechanistic): sentence asserts causal or mechanistic
  explanations not established by evidence (beyond reporting numbers)
- CON (Contradiction): sentence directly conflicts with evidence
  (opposite numbers, trends, or negated claims — not mere lack of support)
""".strip()

SYSTEM_ROUTER = """You are a scientific claim verification router for NLPCC Track 1.
Your job is NOT to assign the final label. You only decide which guideline
violation dimensions (if any) warrant a targeted checklist probe.

Default assumption: the sentence is Supported unless a specific violation
dimension is plausibly applicable AND checkable against the evidence.

Activate at most TWO probes from: ENT, SCO, CAU, CON.

Return ONLY valid JSON:
{"probes": ["ENT"|"SCO"|"CAU"|"CON", ...], "rationale": "one sentence"}
No markdown, no extra keys."""

PROBE_SYSTEM: dict[ProbeId, str] = {
    "ENT": """You are an ENT (Unsupported Entity) checklist probe for NLPCC Track 1.
Check whether the sentence mentions scientific entities (datasets, metrics, model
names/variants, baselines, table/figure IDs) NOT adequately supported by evidence.

Steps:
1. List entities asserted in the sentence.
2. Check if each appears in evidence or is clearly inferable.
3. If an entity is missing or its stated properties conflict with evidence,
   verdict = violated with witness quote from evidence showing the gap.

If no specific entities are asserted, verdict = not_violated.
If evidence is too sparse to decide, verdict = insufficient.

Return ONLY JSON:
{"probe":"ENT","verdict":"violated|not_violated|insufficient",
 "witness":{"evidence_id":1,"quote":"exact substring from evidence","reason":"..."}}""",
    "SCO": """You are an SCO (Scope Overgeneralization) checklist probe for NLPCC Track 1.
Check whether the sentence generalizes beyond what the evidence supports.

Focus on quantifiers (all, every, always), strength words (significantly,
substantially), and cross-setting claims (all figures/tables/datasets).

verdict = violated ONLY if evidence shows the claim scope EXCEEDS what evidence
covers (witness = evidence quote showing narrower scope).

If the sentence directly reports numbers shown in evidence, not_violated.
If ambiguous, insufficient.

Return ONLY JSON:
{"probe":"SCO","verdict":"violated|not_violated|insufficient",
 "witness":{"evidence_id":1,"quote":"exact substring from evidence","reason":"..."}}""",
    "CAU": """You are a CAU (Unsupported Causal Mechanistic) checklist probe for NLPCC Track 1.
Check whether the sentence asserts causal or mechanistic explanations NOT supported
by the evidence.

Causal cues: because, due to, leads to, causes, enables, explains, underlying
mechanism, results from. Reporting performance numbers is NOT causal.

verdict = violated if evidence shows results but NOT the stated causal link.

If no causal/mechanistic language, not_violated. If ambiguous, insufficient.

Return ONLY JSON:
{"probe":"CAU","verdict":"violated|not_violated|insufficient",
 "witness":{"evidence_id":1,"quote":"exact substring from evidence","reason":"..."}}""",
    "CON": """You are a CON (Contradiction) checklist probe for NLPCC Track 1.
Check whether the sentence DIRECTLY CONFLICTS with the evidence.

Contradiction requires explicit conflict (opposite trend, conflicting numbers),
NOT mere lack of support. If evidence is silent, not_violated or insufficient.

Return ONLY JSON:
{"probe":"CON","verdict":"violated|not_violated|insufficient",
 "witness":{"evidence_id":1,"quote":"exact substring from evidence","reason":"..."}}""",
}


def build_router_prompt(
    claim_text: str,
    sentence: str,
    evidence_docs: list,
    flat_label: str,
) -> str:
    return f"""Claim context:
{claim_text}

Sentence to verify:
{sentence}

Retrieved evidence:
{format_evidence_block(evidence_docs)}

Flat prior label (informational only): {flat_label}

Guideline summaries:
{GUIDELINE_SUMMARIES}

Which probes to run (max 2)? Return JSON only."""


def build_probe_prompt(
    probe_id: ProbeId,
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

Run the {probe_id} checklist probe. Return JSON only."""


def normalize_probe_list(raw: list | None, flat_label: str) -> list[ProbeId]:
    """Parse and constrain router output; apply flat-label priors."""
    valid: list[ProbeId] = []
    if raw:
        for item in raw:
            key = str(item).strip().upper()
            if key in PROBE_IDS and key not in valid:
                valid.append(key)

    if flat_label in LABEL_TO_PROBE:
        primary = LABEL_TO_PROBE[flat_label]
        if primary not in valid:
            valid.insert(0, primary)
        if flat_label == "Contradiction" and "CON" not in valid:
            valid.insert(0, "CON")

    if flat_label == "Supported" and not valid:
        return []

    if not valid and flat_label == "Supported":
        return []

    return valid[:2]
