#!/usr/bin/env python3
"""Dry-run smoke test for P3.5 Conditional Verification."""

from __future__ import annotations

import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from src.agents.conditional import ConditionalStats, ConditionalVerifier  # noqa: E402
from src.evidence_builder import EvidenceDoc  # noqa: E402
from src.llm import LLMClassifier  # noqa: E402
from src.rerank.cross_encoder import RerankResult  # noqa: E402
from src.retrieval.types import ScoredDoc  # noqa: E402


def _doc() -> EvidenceDoc:
    return EvidenceDoc(
        doc_id="e1",
        text="Results show accuracy 95% on ImageNet.",
        source_type="caption",
        bundle_index=0,
        caption_index=0,
    )


def _high_rerank() -> list[RerankResult]:
    doc = ScoredDoc(doc=_doc(), score=1.0, source="rrf")
    return [RerankResult(doc=doc, rerank_score=5.0, rank=1)]


def _low_rerank() -> list[RerankResult]:
    doc = ScoredDoc(doc=_doc(), score=1.0, source="rrf")
    return [RerankResult(doc=doc, rerank_score=-1.0, rank=1)]


def test_flat_direct_high_confidence() -> None:
    llm = LLMClassifier(dry_run=True)
    stats = ConditionalStats()
    verifier = ConditionalVerifier(llm, stats=stats)
    label = verifier.classify(
        "We achieve 95% on ImageNet.",
        "We achieve 95% on ImageNet.",
        [_doc()],
        rerank_results=_high_rerank(),
    )
    assert label == "Supported"
    assert stats.flat_calls == 1
    assert stats.flat_direct == 1
    assert stats.verify_triggered == 0
    print(f"[test] flat_direct ok {stats.summary()}")


def test_low_confidence_triggers_verify() -> None:
    llm = LLMClassifier(dry_run=True)
    stats = ConditionalStats()
    verifier = ConditionalVerifier(llm, stats=stats)
    label = verifier.classify(
        "Claim.",
        "Some sentence.",
        [_doc()],
        rerank_results=_low_rerank(),
    )
    assert stats.verify_triggered == 1
    assert stats.verify_low_confidence == 1
    print(f"[test] low_conf verify ok label={label} {stats.summary()}")


if __name__ == "__main__":
    test_flat_direct_high_confidence()
    test_low_confidence_triggers_verify()
    print("[test] all conditional tests passed")
