#!/usr/bin/env python3
"""Dry-run smoke tests for E10 GRACE."""

from __future__ import annotations

import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from src.evidence_builder import EvidenceDoc  # noqa: E402
from src.grace import GraceStats, GraceVerifier  # noqa: E402
from src.grace.fusion import fuse_probe_results  # noqa: E402
from src.grace.witness import ProbeResult, WitnessInfo, quote_in_evidence, validate_witness  # noqa: E402
from src.llm import LLMClassifier  # noqa: E402


def _doc(text: str = "Results show accuracy 95% on ImageNet.") -> EvidenceDoc:
    return EvidenceDoc(
        doc_id="e1",
        text=text,
        source_type="caption",
        bundle_index=0,
        caption_index=0,
    )


def test_witness_validation() -> None:
    doc = _doc("Table 19: Performance on CelebA dataset.")
    assert quote_in_evidence("CelebA", [doc])
    w = WitnessInfo(evidence_id=1, quote="CelebA", reason="")
    assert validate_witness(w, [doc])
    print("[test] witness validation ok")


def test_fusion_requires_witness() -> None:
    violated_no_witness = ProbeResult(
        probe="ENT",
        verdict="violated",
        witness=None,
        witness_valid=False,
        raw_verdict="violated",
    )
    assert fuse_probe_results([violated_no_witness], require_witness=True) == "Supported"
    violated_ok = ProbeResult(
        probe="ENT",
        verdict="violated",
        witness=None,
        witness_valid=True,
        raw_verdict="violated",
    )
    assert (
        fuse_probe_results([violated_ok], require_witness=True)
        == "Unsupported Entity"
    )
    print("[test] fusion witness gate ok")


def test_grace_supported_router_empty() -> None:
    llm = LLMClassifier(dry_run=True)
    stats = GraceStats()
    verifier = GraceVerifier(llm, stats=stats)
    label = verifier.classify(
        "We report results on ImageNet.",
        "The model uses a transformer architecture.",
        [_doc()],
    )
    assert label == "Supported"
    assert stats.flat_calls == 1
    assert stats.router_calls >= 0
    print(f"[test] grace supported ok {stats.summary()}")


def test_grace_flat_negative() -> None:
    llm = LLMClassifier(dry_run=True)
    stats = GraceStats()
    verifier = GraceVerifier(llm, stats=stats, skip_router=True)
    label = verifier.classify(
        "Table 18 shows SFAT results.",
        "Table 18 confirms SFAT on CelebA.",
        [_doc("Table 19: CelebA performance.")],
        record_id="t1",
        sent_idx=0,
    )
    assert label == "Supported"
    print(f"[test] grace flat negative dry-run ok label={label} {stats.summary()}")


def test_grace_conservative() -> None:
    llm = LLMClassifier(dry_run=True)
    stats = GraceStats()
    verifier = GraceVerifier(llm, stats=stats, mode="conservative")
    label = verifier.classify(
        "Claim.",
        "The model uses a transformer.",
        [_doc()],
    )
    assert label == "Supported"
    assert stats.conservative_direct == 1
    assert stats.router_calls == 0
    assert stats.probe_calls == 0
    print(f"[test] conservative ok {stats.summary()}")


if __name__ == "__main__":
    test_witness_validation()
    test_fusion_requires_witness()
    test_grace_supported_router_empty()
    test_grace_flat_negative()
    test_grace_conservative()
    print("[test] all grace tests passed")
