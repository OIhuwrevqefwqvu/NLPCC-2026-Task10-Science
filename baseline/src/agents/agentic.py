"""Branch A: E5 flat + claim decomposition + targeted verification."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from ..evidence_builder import EvidenceDoc
from ..labels import TRACK1_LABELS
from ..llm import LLMClassifier
from ..prompt import build_sentence_prompt, parse_single_label
from ..prompt_agentic import SYSTEM_DECOMPOSE, SYSTEM_TARGETED, decompose_prompt
from ..prompt_cascade import (
    NEGATIVE_STEPS,
    SYSTEM_YESNO,
    build_verification_context,
    negative_step_prompt,
)
from .decompose import parse_atomic_claims
from .parse_yesno import parse_yes_no

AgenticMode = Literal["full", "conservative"]
AgenticTrigger = Literal["flat_direct", "suspected_negative", "decompose_verify"]

_LABEL_TO_QUESTION = dict(NEGATIVE_STEPS)

# Priority when multiple targeted judges fire (worst label wins).
_LABEL_PRIORITY = {
    "Contradiction": 4,
    "Unsupported Entity": 3,
    "Scope Overgeneralization": 2,
    "Unsupported Causal Mechanistic": 1,
    "Supported": 0,
}

_SUSPICION_RE = re.compile(
    r"\b("
    r"figure|fig\.|table|shown in|shows that|demonstrate|outperform|"
    r"accuracy|compared|comparison|higher|lower|better|worse|"
    r"all datasets|across|overall|significant|increase|decrease|"
    r"roc|auc|precision|recall|f1|score|percent|%"
    r")\b",
    re.IGNORECASE,
)

_DECOMPOSE_JUDGE_ORDER = [
    "Contradiction",
    "Unsupported Entity",
    "Scope Overgeneralization",
    "Unsupported Causal Mechanistic",
]


@dataclass
class AgenticDecisionRecord:
    record_id: str
    sent_idx: int
    sentence: str
    flat_label: str
    final_label: str
    trigger: AgenticTrigger
    atomic_claims: list[str]
    overridden: bool
    verified: bool

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "sent_idx": self.sent_idx,
            "sentence": self.sentence,
            "flat_label": self.flat_label,
            "final_label": self.final_label,
            "trigger": self.trigger,
            "atomic_claims": self.atomic_claims,
            "overridden": self.overridden,
            "verified": self.verified,
        }


@dataclass
class AgenticStats:
    flat_calls: int = 0
    flat_direct: int = 0
    verify_triggered: int = 0
    suspected_negative: int = 0
    decompose_verify: int = 0
    decompose_calls: int = 0
    targeted_judge_calls: int = 0
    overrides: int = 0
    decisions: list[AgenticDecisionRecord] | None = None

    def __post_init__(self) -> None:
        if self.decisions is None:
            self.decisions = []

    @property
    def total_llm_calls(self) -> int:
        return self.flat_calls + self.decompose_calls + self.targeted_judge_calls

    def summary(self) -> str:
        return (
            f"agentic: flat={self.flat_calls} direct={self.flat_direct} "
            f"verify={self.verify_triggered} "
            f"(neg={self.suspected_negative} decompose={self.decompose_verify}) "
            f"decompose={self.decompose_calls} targeted={self.targeted_judge_calls} "
            f"overrides={self.overrides} total_llm={self.total_llm_calls}"
        )


def sentence_needs_decompose(sentence: str) -> bool:
    return bool(_SUSPICION_RE.search(sentence))


class AgenticVerifier:
    """Branch A: Hybrid Retrieval + E5 Flat + on-demand Decompose + Targeted Judge.

    Triggers (conservative — no rerank gating):
      1. flat == Supported and no suspicion keywords → flat_direct (identical to E5)
      2. flat != Supported → targeted judge for flat label; NO → revert Supported
      3. flat == Supported and suspicion keywords → decompose + targeted judges
    """

    def __init__(
        self,
        llm: LLMClassifier,
        *,
        mode: AgenticMode = "full",
        stats: AgenticStats | None = None,
        decision_log_path: str | None = None,
    ):
        self.llm = llm
        self.mode = mode
        self.stats = stats or AgenticStats()
        self.decision_log_path = decision_log_path
        print(f"[agentic] mode={mode}")

    def _log(self, record: AgenticDecisionRecord) -> None:
        if self.stats.decisions is not None:
            self.stats.decisions.append(record)
        if not self.decision_log_path:
            return
        with open(self.decision_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def _yes_no(self, user_prompt: str) -> bool:
        raw = self.llm.chat(SYSTEM_YESNO, user_prompt, max_tokens=8)
        if self.llm.dry_run:
            return "YES" in raw.upper()
        return parse_yes_no(raw, default=False)

    def _flat(self, claim_text: str, sentence: str, evidence: list[EvidenceDoc]) -> str:
        prompt = build_sentence_prompt(claim_text, sentence, evidence)
        self.stats.flat_calls += 1
        label = self.llm.classify_sentence(prompt)
        print(f"[agentic] flat -> {label}")
        return label

    def _decompose(self, claim_text: str, sentence: str) -> list[str]:
        prompt = decompose_prompt(claim_text, sentence)
        self.stats.decompose_calls += 1
        raw = self.llm.chat(SYSTEM_DECOMPOSE, prompt, max_tokens=256)
        if self.llm.dry_run:
            return [sentence]
        claims = parse_atomic_claims(raw, sentence)
        print(f"[agentic] decompose -> {len(claims)} claims")
        return claims

    def _targeted_judge(
        self,
        context: str,
        label: str,
        *,
        unit: str | None = None,
    ) -> bool:
        question = _LABEL_TO_QUESTION.get(label)
        if question is None:
            return False
        ctx = context
        if unit:
            ctx = context.replace(
                "Sentence to verify:",
                f"Atomic claim to verify:\n{unit}\n\nOriginal sentence:",
                1,
            )
        prompt = negative_step_prompt(ctx, question)
        self.stats.targeted_judge_calls += 1
        ok = self._yes_no(prompt)
        print(f"[agentic] targeted {label} -> {'YES' if ok else 'NO'}")
        return ok

    def _pick_worst(self, labels: list[str]) -> str:
        if not labels:
            return "Supported"
        return max(labels, key=lambda lb: _LABEL_PRIORITY.get(lb, 0))

    def _verify_decomposed(
        self,
        context: str,
        atomic_claims: list[str],
    ) -> str:
        fired: list[str] = []
        for unit in atomic_claims:
            for label in _DECOMPOSE_JUDGE_ORDER:
                if self._targeted_judge(context, label, unit=unit):
                    fired.append(label)
                    break
        return self._pick_worst(fired) if fired else "Supported"

    def _verify_suspected_negative(self, context: str, flat_label: str) -> str:
        if self._targeted_judge(context, flat_label):
            return flat_label
        return "Supported"

    def classify(
        self,
        claim_text: str,
        sentence: str,
        evidence: list[EvidenceDoc],
        *,
        record_id: str = "",
        sent_idx: int = 0,
    ) -> str:
        context = build_verification_context(claim_text, sentence, evidence)
        flat_label = self._flat(claim_text, sentence, evidence)
        atomic_claims: list[str] = []

        if flat_label != "Supported":
            trigger: AgenticTrigger = "suspected_negative"
            self.stats.verify_triggered += 1
            self.stats.suspected_negative += 1
            print(f"[agentic] verify trigger=suspected_negative flat={flat_label}")
            label = self._verify_suspected_negative(context, flat_label)
        elif sentence_needs_decompose(sentence) and self.mode == "full":
            trigger = "decompose_verify"
            self.stats.verify_triggered += 1
            self.stats.decompose_verify += 1
            atomic_claims = self._decompose(claim_text, sentence)
            print(f"[agentic] verify trigger=decompose_verify")
            label = self._verify_decomposed(context, atomic_claims)
        else:
            trigger = "flat_direct"
            self.stats.flat_direct += 1
            label = flat_label
            print(f"[agentic] flat_direct -> {label}")

        if label not in TRACK1_LABELS:
            label = parse_single_label(label)

        overridden = label != flat_label
        if overridden:
            self.stats.overrides += 1
            print(f"[agentic] override {flat_label} -> {label}")

        self._log(
            AgenticDecisionRecord(
                record_id=record_id,
                sent_idx=sent_idx,
                sentence=sentence,
                flat_label=flat_label,
                final_label=label,
                trigger=trigger,
                atomic_claims=atomic_claims,
                overridden=overridden,
                verified=trigger != "flat_direct",
            )
        )
        return label
