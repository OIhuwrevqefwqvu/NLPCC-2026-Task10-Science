"""P3.5 Conditional Verification Layer — E5 flat + on-demand adaptive verify."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Literal

from ..evidence_builder import EvidenceDoc
from ..labels import TRACK1_LABELS
from ..llm import LLMClassifier
from ..prompt import build_sentence_prompt, parse_single_label
from ..prompt_cascade import (
    NEGATIVE_STEPS,
    SYSTEM_REFLECT,
    SYSTEM_STAGE1,
    SYSTEM_YESNO,
    build_verification_context,
    negative_step_prompt,
    reflection_prompt,
    stage1_supported_prompt,
)
from ..rerank.cross_encoder import RerankResult
from .parse_yesno import parse_yes_no

VerifyTrigger = Literal["flat_direct", "suspected_negative", "low_confidence"]
_LABEL_TO_QUESTION = dict(NEGATIVE_STEPS)


@dataclass
class DecisionRecord:
    """Per-sentence P3.5 decision trace for convergence analysis."""

    record_id: str
    sent_idx: int
    sentence: str
    flat_label: str
    final_label: str
    trigger: VerifyTrigger
    rerank_score: float | None
    rerank_conf: float | None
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
            "rerank_score": self.rerank_score,
            "rerank_conf": self.rerank_conf,
            "overridden": self.overridden,
            "verified": self.verified,
        }


def _sigmoid(x: float) -> float:
    x = max(min(x, 20.0), -20.0)
    return 1.0 / (1.0 + math.exp(-x))


def retrieval_confidence(rerank_results: list[RerankResult]) -> float | None:
    """Map top cross-encoder score to [0, 1]; None if no rerank scores."""
    if not rerank_results:
        return None
    return _sigmoid(rerank_results[0].rerank_score)


@dataclass
class ConditionalStats:
    flat_calls: int = 0
    flat_direct: int = 0
    verify_triggered: int = 0
    verify_suspected_negative: int = 0
    verify_low_confidence: int = 0
    targeted_judge_calls: int = 0
    negative_cascade_calls: int = 0
    stage1_verify_calls: int = 0
    reflection_calls: int = 0
    verify_overrides: int = 0
    decisions: list[DecisionRecord] | None = None

    def __post_init__(self) -> None:
        if self.decisions is None:
            self.decisions = []

    @property
    def total_llm_calls(self) -> int:
        return (
            self.flat_calls
            + self.targeted_judge_calls
            + self.negative_cascade_calls
            + self.stage1_verify_calls
            + self.reflection_calls
        )

    def summary(self) -> str:
        return (
            f"conditional: flat={self.flat_calls} direct={self.flat_direct} "
            f"verify={self.verify_triggered} "
            f"(neg={self.verify_suspected_negative} low_conf={self.verify_low_confidence}) "
            f"targeted={self.targeted_judge_calls} negative={self.negative_cascade_calls} "
            f"stage1={self.stage1_verify_calls} overrides={self.verify_overrides} "
            f"total_llm={self.total_llm_calls}"
        )


class ConditionalVerifier:
    """E5 flat baseline + on-demand Adaptive Verification.

    Flat always uses the unchanged E5 sentence prompt (identical to ``flat`` classifier).
    Adaptive Verification runs ONLY when:
      - flat predicts a non-Supported label (suspected negative), or
      - flat predicts Supported but retrieval confidence is below threshold.

    All other samples return the flat prediction unchanged.
    """

    def __init__(
        self,
        llm: LLMClassifier,
        *,
        rerank_conf_threshold: float = 0.85,
        use_reflection: bool = False,
        stats: ConditionalStats | None = None,
        decision_log_path: str | None = None,
    ):
        self.llm = llm
        self.rerank_conf_threshold = rerank_conf_threshold
        self.use_reflection = use_reflection
        self.stats = stats or ConditionalStats()
        self.decision_log_path = decision_log_path

    def _log_decision(self, record: DecisionRecord) -> None:
        if self.stats.decisions is not None:
            self.stats.decisions.append(record)
        if not self.decision_log_path:
            return
        with open(self.decision_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def _yes_no(
        self,
        user_prompt: str,
        *,
        system: str = SYSTEM_YESNO,
        default: bool = False,
    ) -> bool:
        raw = self.llm.chat(system, user_prompt, max_tokens=8)
        if self.llm.dry_run:
            return "YES" in raw.upper() or "SUPPORTED" in raw.upper()
        return parse_yes_no(raw, default=default)

    def _flat_classify(
        self,
        claim_text: str,
        sentence: str,
        evidence: list[EvidenceDoc],
    ) -> str:
        """E5 flat — same prompt and parser as ``classifier=flat``."""
        prompt = build_sentence_prompt(claim_text, sentence, evidence)
        self.stats.flat_calls += 1
        label = self.llm.classify_sentence(prompt)
        print(f"[conditional] flat -> {label}")
        return label

    def _should_verify(
        self,
        flat_label: str,
        rerank_results: list[RerankResult],
    ) -> tuple[bool, VerifyTrigger, float | None]:
        if flat_label != "Supported":
            return True, "suspected_negative", retrieval_confidence(rerank_results)

        conf = retrieval_confidence(rerank_results)
        if conf is None:
            return False, "flat_direct", None
        if conf < self.rerank_conf_threshold:
            return True, "low_confidence", conf
        return False, "flat_direct", conf

    def _targeted_judge(self, context: str, label: str) -> bool:
        question = _LABEL_TO_QUESTION.get(label)
        if question is None:
            return False
        prompt = negative_step_prompt(context, question)
        self.stats.targeted_judge_calls += 1
        ok = self._yes_no(prompt, default=False)
        print(f"[conditional] targeted {label} -> {'YES' if ok else 'NO'}")
        return ok

    def _negative_cascade(
        self,
        context: str,
        *,
        skip_label: str | None = None,
        fallback: str = "Supported",
    ) -> str:
        for label, question in NEGATIVE_STEPS:
            if label == skip_label:
                continue
            prompt = negative_step_prompt(context, question)
            self.stats.negative_cascade_calls += 1
            if self._yes_no(prompt, default=False):
                print(f"[conditional] cascade -> {label}")
                return label
        print(f"[conditional] cascade all NO -> {fallback}")
        return fallback

    def _stage1_verify(self, context: str) -> bool:
        self.stats.stage1_verify_calls += 1
        ok = self._yes_no(
            stage1_supported_prompt(context),
            system=SYSTEM_STAGE1,
            default=True,
        )
        print(f"[conditional] stage1 -> {'Supported' if ok else 'NOT Supported'}")
        return ok

    def _reflect(self, context: str, initial: str) -> str:
        prompt = reflection_prompt(context, initial)
        self.stats.reflection_calls += 1
        raw = self.llm.chat(SYSTEM_REFLECT, prompt, max_tokens=32)
        if self.llm.dry_run:
            return initial
        final = parse_single_label(raw)
        if final != initial:
            print(f"[conditional] reflection {initial} -> {final}")
        return final

    def _adaptive_verify(
        self,
        context: str,
        flat_label: str,
        trigger: VerifyTrigger,
    ) -> str:
        """On-demand verification; may override flat but never replaces flat as primary."""
        if trigger == "suspected_negative":
            if self._targeted_judge(context, flat_label):
                return flat_label
            return self._negative_cascade(context, skip_label=flat_label)

        # low_confidence Supported
        if self._stage1_verify(context):
            return "Supported"
        return self._negative_cascade(context)

    def classify(
        self,
        claim_text: str,
        sentence: str,
        evidence: list[EvidenceDoc],
        *,
        rerank_results: list[RerankResult] | None = None,
        record_id: str = "",
        sent_idx: int = 0,
    ) -> str:
        context = build_verification_context(claim_text, sentence, evidence)
        rerank_results = rerank_results or []
        rerank_score = rerank_results[0].rerank_score if rerank_results else None

        flat_label = self._flat_classify(claim_text, sentence, evidence)
        need_verify, trigger, conf = self._should_verify(flat_label, rerank_results)

        if not need_verify:
            self.stats.flat_direct += 1
            conf_str = f" conf={conf:.2f}" if conf is not None else ""
            print(f"[conditional] flat_direct -> {flat_label}{conf_str}")
            label = flat_label
        else:
            self.stats.verify_triggered += 1
            if trigger == "suspected_negative":
                self.stats.verify_suspected_negative += 1
            else:
                self.stats.verify_low_confidence += 1
            conf_str = f" conf={conf:.2f}" if conf is not None else ""
            print(
                f"[conditional] adaptive_verify trigger={trigger} "
                f"flat={flat_label}{conf_str}"
            )
            label = self._adaptive_verify(context, flat_label, trigger)
            overridden = label != flat_label
            if overridden:
                self.stats.verify_overrides += 1
                print(f"[conditional] override {flat_label} -> {label}")

        if label not in TRACK1_LABELS:
            label = parse_single_label(label)
        if self.use_reflection and need_verify:
            label = self._reflect(context, label)

        self._log_decision(
            DecisionRecord(
                record_id=record_id,
                sent_idx=sent_idx,
                sentence=sentence,
                flat_label=flat_label,
                final_label=label,
                trigger=trigger if not need_verify else trigger,
                rerank_score=rerank_score,
                rerank_conf=conf,
                overridden=(label != flat_label),
                verified=need_verify,
            )
        )
        return label
