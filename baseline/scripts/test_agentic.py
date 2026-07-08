#!/usr/bin/env python3
"""Dry-run smoke test for Branch A Agentic Verifier."""

from __future__ import annotations

import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from src.agents.agentic import AgenticStats, AgenticVerifier, sentence_needs_decompose  # noqa: E402
from src.evidence_builder import EvidenceDoc  # noqa: E402
from src.llm import LLMClassifier  # noqa: E402


def _doc() -> EvidenceDoc:
    return EvidenceDoc(
        doc_id="e1",
        text="Results show accuracy 95% on ImageNet.",
        source_type="caption",
        bundle_index=0,
        caption_index=0,
    )


def test_flat_direct() -> None:
    llm = LLMClassifier(dry_run=True)
    stats = AgenticStats()
    verifier = AgenticVerifier(llm, stats=stats)
    sentence = "The model uses a transformer architecture."
    assert not sentence_needs_decompose(sentence)
    label = verifier.classify(
        "Claim about architecture.",
        sentence,
        [_doc()],
    )
    assert label == "Supported"
    assert stats.flat_calls == 1
    assert stats.flat_direct == 1
    assert stats.verify_triggered == 0
    print(f"[test] flat_direct ok {stats.summary()}")


def test_decompose_verify() -> None:
    llm = LLMClassifier(dry_run=True)
    stats = AgenticStats()
    verifier = AgenticVerifier(llm, stats=stats)
    sentence = "Figure 1 shows 95% accuracy compared to baseline."
    assert sentence_needs_decompose(sentence)
    label = verifier.classify(
        "We achieve 95% on ImageNet.",
        sentence,
        [_doc()],
    )
    assert stats.verify_triggered == 1
    assert stats.decompose_verify == 1
    assert stats.decompose_calls >= 1
    assert stats.targeted_judge_calls >= 1
    print(f"[test] decompose_verify ok label={label} {stats.summary()}")


def test_conservative_skips_decompose() -> None:
    llm = LLMClassifier(dry_run=True)
    stats = AgenticStats()
    verifier = AgenticVerifier(llm, stats=stats, mode="conservative")
    sentence = "Figure 1 shows 95% accuracy compared to baseline."
    assert sentence_needs_decompose(sentence)
    label = verifier.classify(
        "We achieve 95% on ImageNet.",
        sentence,
        [_doc()],
    )
    assert label == "Supported"
    assert stats.flat_direct == 1
    assert stats.decompose_verify == 0
    assert stats.verify_triggered == 0
    print(f"[test] conservative ok label={label} {stats.summary()}")


if __name__ == "__main__":
    test_flat_direct()
    test_decompose_verify()
    test_conservative_skips_decompose()
    print("[test] all agentic tests passed")
