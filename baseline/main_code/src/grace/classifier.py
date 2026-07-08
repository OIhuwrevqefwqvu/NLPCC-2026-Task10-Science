"""E10 GRACE verifier: flat prior + guideline router + witnessed probes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal

from ..evidence_builder import EvidenceDoc
from ..labels import TRACK1_LABELS
from ..llm import LLMClassifier
from ..prompt import build_sentence_prompt, parse_single_label
from .fusion import fuse_probe_results
from .probes import (
    LABEL_TO_PROBE,
    PROBE_IDS,
    SYSTEM_ROUTER,
    ProbeId,
    build_probe_prompt,
    build_router_prompt,
    normalize_probe_list,
)
from .witness import ProbeResult, parse_probe_response, validate_witness

GraceTrigger = Literal[
    "flat_only",
    "conservative_flat_direct",
    "router_empty",
    "probes_all_clear",
    "probe_override",
    "flat_negative_confirmed",
]

GraceMode = Literal["full", "conservative"]


@dataclass
class GraceDecisionRecord:
    record_id: str
    sent_idx: int
    sentence: str
    flat_label: str
    final_label: str
    trigger: GraceTrigger
    probes_requested: list[str]
    probe_results: list[dict]
    overridden: bool
    require_witness: bool
    mode: str = "full"

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "sent_idx": self.sent_idx,
            "sentence": self.sentence,
            "flat_label": self.flat_label,
            "final_label": self.final_label,
            "trigger": self.trigger,
            "probes_requested": self.probes_requested,
            "probe_results": self.probe_results,
            "overridden": self.overridden,
            "require_witness": self.require_witness,
            "mode": self.mode,
        }


@dataclass
class GraceStats:
    flat_calls: int = 0
    router_calls: int = 0
    probe_calls: int = 0
    flat_only: int = 0
    conservative_direct: int = 0
    router_empty: int = 0
    probes_all_clear: int = 0
    probe_override: int = 0
    witness_rejected: int = 0
    overrides: int = 0
    decisions: list[GraceDecisionRecord] = field(default_factory=list)

    @property
    def total_llm_calls(self) -> int:
        return self.flat_calls + self.router_calls + self.probe_calls

    def summary(self) -> str:
        return (
            f"grace: flat={self.flat_calls} router={self.router_calls} "
            f"probes={self.probe_calls} total_llm={self.total_llm_calls} "
            f"flat_only={self.flat_only} conservative_direct={self.conservative_direct} "
            f"all_clear={self.probes_all_clear} override={self.probe_override} "
            f"witness_rejected={self.witness_rejected} overrides={self.overrides}"
        )


def _parse_router_probes(raw: str) -> list[ProbeId]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        obj = json.loads(text)
        probes = obj.get("probes", [])
        if isinstance(probes, list):
            out: list[ProbeId] = []
            for p in probes:
                key = str(p).strip().upper()
                if key in PROBE_IDS and key not in out:
                    out.append(key)
            return out
    except (json.JSONDecodeError, TypeError) as exc:
        print(f"[grace] router JSON parse failed: {exc}; raw={raw[:80]!r}")
    return []


class GraceVerifier:
    """GRACE: Flat prior + Guideline Router + Witnessed Probe Bank + Fusion."""

    def __init__(
        self,
        llm: LLMClassifier,
        *,
        require_witness: bool = True,
        skip_router: bool = False,
        mode: GraceMode = "full",
        stats: GraceStats | None = None,
        decision_log_path: str | None = None,
    ):
        self.llm = llm
        self.require_witness = require_witness
        self.skip_router = skip_router
        self.mode = mode
        self.stats = stats or GraceStats()
        self.decision_log_path = decision_log_path
        print(
            f"[grace] mode={mode} require_witness={require_witness} "
            f"skip_router={skip_router}"
        )

    def _log(self, record: GraceDecisionRecord) -> None:
        self.stats.decisions.append(record)
        if not self.decision_log_path:
            return
        with open(self.decision_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def _flat(
        self, claim_text: str, sentence: str, evidence: list[EvidenceDoc]
    ) -> str:
        prompt = build_sentence_prompt(claim_text, sentence, evidence)
        self.stats.flat_calls += 1
        label = self.llm.classify_sentence(prompt)
        print(f"[grace] flat -> {label}")
        return label

    def _route(
        self,
        claim_text: str,
        sentence: str,
        evidence: list[EvidenceDoc],
        flat_label: str,
    ) -> list[ProbeId]:
        if self.skip_router:
            if flat_label in LABEL_TO_PROBE:
                return [LABEL_TO_PROBE[flat_label]]
            return []

        prompt = build_router_prompt(claim_text, sentence, evidence, flat_label)
        self.stats.router_calls += 1
        raw = self.llm.chat(SYSTEM_ROUTER, prompt, max_tokens=128)
        if self.llm.dry_run:
            if flat_label in LABEL_TO_PROBE:
                return [LABEL_TO_PROBE[flat_label]]
            return []
        probes = _parse_router_probes(raw)
        probes = normalize_probe_list(probes, flat_label)
        print(f"[grace] router -> {probes}")
        return probes

    def _run_probe(
        self,
        probe_id: ProbeId,
        claim_text: str,
        sentence: str,
        evidence: list[EvidenceDoc],
    ) -> ProbeResult:
        from .probes import PROBE_SYSTEM

        system = PROBE_SYSTEM[probe_id]
        prompt = build_probe_prompt(probe_id, claim_text, sentence, evidence)
        self.stats.probe_calls += 1
        raw = self.llm.chat(system, prompt, max_tokens=256)
        if self.llm.dry_run:
            return ProbeResult(
                probe=probe_id,
                verdict="not_violated",
                witness=None,
                witness_valid=False,
                raw_verdict="not_violated",
            )
        result = parse_probe_response(raw, probe_id)
        result.witness_valid = validate_witness(result.witness, evidence)
        eff = result.effective_verdict if self.require_witness else result.verdict
        print(
            f"[grace] probe {probe_id} -> {result.verdict} "
            f"witness_ok={result.witness_valid} effective={eff}"
        )
        if result.verdict == "violated" and not result.witness_valid:
            self.stats.witness_rejected += 1
        return result

    def _probe_result_dict(self, result: ProbeResult) -> dict:
        witness = None
        if result.witness:
            witness = {
                "evidence_id": result.witness.evidence_id,
                "quote": result.witness.quote,
                "reason": result.witness.reason,
            }
        return {
            "probe": result.probe,
            "verdict": result.verdict,
            "effective_verdict": (
                result.effective_verdict if self.require_witness else result.verdict
            ),
            "witness": witness,
            "witness_valid": result.witness_valid,
        }

    def classify(
        self,
        claim_text: str,
        sentence: str,
        evidence: list[EvidenceDoc],
        *,
        record_id: str = "",
        sent_idx: int = 0,
    ) -> str:
        flat_label = self._flat(claim_text, sentence, evidence)
        probes: list[ProbeId] = []
        probe_results: list[ProbeResult] = []

        if self.mode == "conservative" and flat_label == "Supported":
            self.stats.conservative_direct += 1
            self.stats.flat_only += 1
            final_label = "Supported"
            trigger: GraceTrigger = "conservative_flat_direct"
        elif flat_label == "Supported":
            probes = self._route(claim_text, sentence, evidence, flat_label)
            if not probes:
                self.stats.router_empty += 1
                self.stats.flat_only += 1
                trigger: GraceTrigger = "router_empty"
                final_label = "Supported"
                probe_results = []
            else:
                probe_results = [
                    self._run_probe(pid, claim_text, sentence, evidence)
                    for pid in probes
                ]
                final_label = fuse_probe_results(
                    probe_results, require_witness=self.require_witness
                )
                if final_label == "Supported":
                    self.stats.probes_all_clear += 1
                    trigger = "probes_all_clear"
                else:
                    self.stats.probe_override += 1
                    trigger = "probe_override"
        else:
            probes = self._route(claim_text, sentence, evidence, flat_label)
            if not probes and flat_label in LABEL_TO_PROBE:
                probes = [LABEL_TO_PROBE[flat_label]]
            probe_results = [
                self._run_probe(pid, claim_text, sentence, evidence)
                for pid in probes
            ] if probes else []
            fused = fuse_probe_results(
                probe_results, require_witness=self.require_witness
            )
            if fused != "Supported":
                final_label = fused
                trigger = "flat_negative_confirmed"
                self.stats.probe_override += 1
            elif self.require_witness:
                final_label = "Supported"
                trigger = "probes_all_clear"
                self.stats.probes_all_clear += 1
            else:
                final_label = flat_label
                trigger = "flat_only"
                self.stats.flat_only += 1

        if final_label not in TRACK1_LABELS:
            final_label = parse_single_label(final_label)

        overridden = final_label != flat_label
        if overridden:
            self.stats.overrides += 1
            print(f"[grace] override {flat_label} -> {final_label}")

        self._log(
            GraceDecisionRecord(
                record_id=record_id,
                sent_idx=sent_idx,
                sentence=sentence,
                flat_label=flat_label,
                final_label=final_label,
                trigger=trigger,
                probes_requested=list(probes) if probes else [],
                probe_results=[self._probe_result_dict(r) for r in probe_results],
                overridden=overridden,
                require_witness=self.require_witness,
                mode=self.mode,
            )
        )
        return final_label
