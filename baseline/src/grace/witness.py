"""Witness validation for GRACE probes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..evidence_builder import EvidenceDoc


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


@dataclass
class WitnessInfo:
    evidence_id: int
    quote: str
    reason: str = ""

    @classmethod
    def from_dict(cls, obj: dict[str, Any] | None) -> WitnessInfo | None:
        if not obj or not isinstance(obj, dict):
            return None
        eid = obj.get("evidence_id")
        quote = obj.get("quote", "")
        if not isinstance(eid, int) or not isinstance(quote, str) or not quote.strip():
            return None
        reason = obj.get("reason", "")
        if not isinstance(reason, str):
            reason = str(reason)
        return cls(evidence_id=eid, quote=quote.strip(), reason=reason.strip())


@dataclass
class ProbeResult:
    probe: str
    verdict: str
    witness: WitnessInfo | None
    witness_valid: bool
    raw_verdict: str

    @property
    def effective_verdict(self) -> str:
        if self.verdict == "violated" and not self.witness_valid:
            return "insufficient"
        return self.verdict


def quote_in_evidence(quote: str, evidence_docs: list[EvidenceDoc]) -> bool:
    norm_quote = _normalize_text(quote)
    if len(norm_quote) < 4:
        return False
    for doc in evidence_docs:
        if norm_quote in _normalize_text(doc.text):
            return True
    return False


def validate_witness(
    witness: WitnessInfo | None,
    evidence_docs: list[EvidenceDoc],
) -> bool:
    if witness is None:
        return False
    if witness.evidence_id < 1 or witness.evidence_id > len(evidence_docs):
        return False
    doc = evidence_docs[witness.evidence_id - 1]
    return quote_in_evidence(witness.quote, [doc]) or quote_in_evidence(
        witness.quote, evidence_docs
    )


def parse_probe_response(raw: str, expected_probe: str) -> ProbeResult:
    """Parse LLM JSON probe output with fallbacks."""
    import json

    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]

    verdict = "insufficient"
    witness: WitnessInfo | None = None
    probe = expected_probe

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            probe = str(obj.get("probe", expected_probe)).upper()
            raw_verdict = str(obj.get("verdict", "insufficient")).lower().strip()
            if raw_verdict in ("violated", "not_violated", "insufficient"):
                verdict = raw_verdict
            witness = WitnessInfo.from_dict(obj.get("witness"))
    except (json.JSONDecodeError, TypeError) as exc:
        print(f"[grace] probe JSON parse failed: {exc}; raw={raw[:80]!r}")
        raw_verdict = "insufficient"
        return ProbeResult(
            probe=expected_probe,
            verdict="insufficient",
            witness=None,
            witness_valid=False,
            raw_verdict=raw_verdict,
        )

    return ProbeResult(
        probe=probe,
        verdict=verdict,
        witness=witness,
        witness_valid=False,
        raw_verdict=verdict,
    )
