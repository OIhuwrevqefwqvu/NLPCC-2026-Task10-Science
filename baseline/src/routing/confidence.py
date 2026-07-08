"""Confidence-based routing to reduce LLM API calls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..labels import DEFAULT_NEGATIVE
from ..rerank.cross_encoder import RerankResult


@dataclass
class RoutingDecision:
    use_llm: bool
    label: Optional[str]
    confidence: float
    reason: str


@dataclass
class RoutingStats:
    llm_calls: int = 0
    routed_supported: int = 0
    routed_negative: int = 0

    def summary(self) -> str:
        total = self.llm_calls + self.routed_supported + self.routed_negative
        skipped = self.routed_supported + self.routed_negative
        pct = (100.0 * skipped / total) if total else 0.0
        return (
            f"routing: llm={self.llm_calls} supported={self.routed_supported} "
            f"negative={self.routed_negative} api_saved={pct:.1f}%"
        )


def _sigmoid(x: float) -> float:
    import math

    x = max(min(x, 20.0), -20.0)
    return 1.0 / (1.0 + math.exp(-x))


def route_by_rerank(
    rerank_results: list[RerankResult],
    *,
    high_threshold: float = 2.5,
    low_threshold: float = -999.0,
    margin_threshold: float = 0.5,
    route_negative: bool = False,
) -> RoutingDecision:
    """
    Decide whether to skip LLM based on cross-encoder scores (ms-marco scale ~[-12, 12]).

    Default policy (budget-friendly):
    - High relevance + margin → Supported (skip LLM)
    - Otherwise → always call LLM
    - Optional route_negative: low score → Unsupported Entity
    """
    if not rerank_results:
        return RoutingDecision(
            use_llm=True,
            label=None,
            confidence=0.0,
            reason="no_evidence",
        )

    top = rerank_results[0].rerank_score
    second = rerank_results[1].rerank_score if len(rerank_results) > 1 else top - margin_threshold
    margin = top - second
    conf = _sigmoid(top)

    if top >= high_threshold and margin >= margin_threshold:
        return RoutingDecision(
            use_llm=False,
            label="Supported",
            confidence=conf,
            reason=f"high_relevance top={top:.3f} margin={margin:.3f}",
        )

    if route_negative and top <= low_threshold:
        return RoutingDecision(
            use_llm=False,
            label=DEFAULT_NEGATIVE,
            confidence=1.0 - conf,
            reason=f"low_relevance top={top:.3f}",
        )

    return RoutingDecision(
        use_llm=True,
        label=None,
        confidence=conf,
        reason=f"ambiguous top={top:.3f} margin={margin:.3f}",
    )
