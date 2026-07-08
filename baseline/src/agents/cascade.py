"""P3 cascade + reflection sentence classifier."""

from __future__ import annotations

from dataclasses import dataclass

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
from .parse_yesno import parse_yes_no


@dataclass
class CascadeStats:
    stage1_calls: int = 0
    negative_calls: int = 0
    flat_fallback_calls: int = 0
    reflection_calls: int = 0
    supported_early: int = 0

    @property
    def total_llm_calls(self) -> int:
        return (
            self.stage1_calls
            + self.negative_calls
            + self.flat_fallback_calls
            + self.reflection_calls
        )

    def summary(self) -> str:
        return (
            f"cascade: stage1={self.stage1_calls} negative={self.negative_calls} "
            f"flat_fallback={self.flat_fallback_calls} "
            f"reflect={self.reflection_calls} supported_early={self.supported_early} "
            f"total_llm={self.total_llm_calls}"
        )


class CascadeVerifier:
    """Two-stage verification: Supported? → sequential negative cascade → optional reflection."""

    def __init__(
        self,
        llm: LLMClassifier,
        *,
        use_reflection: bool = False,
        stats: CascadeStats | None = None,
    ):
        self.llm = llm
        self.use_reflection = use_reflection
        self.stats = stats or CascadeStats()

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
        prompt = build_sentence_prompt(claim_text, sentence, evidence)
        self.stats.flat_fallback_calls += 1
        label = self.llm.classify_sentence(prompt)
        print(f"[cascade] flat fallback -> {label}")
        return label

    def _negative_cascade(
        self,
        claim_text: str,
        sentence: str,
        context: str,
        evidence: list[EvidenceDoc],
    ) -> str:
        for label, question in NEGATIVE_STEPS:
            prompt = negative_step_prompt(context, question)
            self.stats.negative_calls += 1
            if self._yes_no(prompt, default=False):
                print(f"[cascade] negative -> {label}")
                return label
        return self._flat_classify(claim_text, sentence, evidence)

    def _reflect(self, context: str, initial: str) -> str:
        prompt = reflection_prompt(context, initial)
        self.stats.reflection_calls += 1
        raw = self.llm.chat(SYSTEM_REFLECT, prompt, max_tokens=32)
        if self.llm.dry_run:
            return initial
        final = parse_single_label(raw)
        if final != initial:
            print(f"[cascade] reflection {initial} -> {final}")
        return final

    def classify(
        self,
        claim_text: str,
        sentence: str,
        evidence: list[EvidenceDoc],
    ) -> str:
        context = build_verification_context(claim_text, sentence, evidence)

        self.stats.stage1_calls += 1
        if self._yes_no(
            stage1_supported_prompt(context),
            system=SYSTEM_STAGE1,
            default=True,
        ):
            label = "Supported"
            self.stats.supported_early += 1
            print("[cascade] stage1 -> Supported")
        else:
            label = self._negative_cascade(claim_text, sentence, context, evidence)

        if label not in TRACK1_LABELS:
            label = parse_single_label(label)

        if self.use_reflection:
            label = self._reflect(context, label)

        return label
