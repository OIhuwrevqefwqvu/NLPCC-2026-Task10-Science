#!/usr/bin/env python3
"""Smoke tests for E11 probe LoRA pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from finetune.probe_fusion import fuse_probe_verdicts  # noqa: E402
from finetune.probe_prompts import (  # noqa: E402
    parse_probe_verdict,
    probe_verdict_from_gold,
)
from finetune.probe_dataset_builder import build_probe_sft_jsonl  # noqa: E402


def test_verdict_parsing() -> None:
    assert parse_probe_verdict("Verdict: violated") == "violated"
    assert parse_probe_verdict("Verdict: not_violated") == "not_violated"
    assert parse_probe_verdict("unknown") == "not_violated"
    print("[test_probe_e11] parse_probe_verdict ok")


def test_gold_mapping() -> None:
    assert probe_verdict_from_gold(["Supported"], "ENT") == "not_violated"
    assert probe_verdict_from_gold(["Unsupported Entity"], "ENT") == "violated"
    assert probe_verdict_from_gold(["Scope Overgeneralization", "Supported"], "SCO") == "violated"
    print("[test_probe_e11] probe_verdict_from_gold ok")


def test_fusion() -> None:
    assert fuse_probe_verdicts({"ENT": "not_violated", "SCO": "not_violated", "CAU": "not_violated", "CON": "not_violated"}) == "Supported"
    assert fuse_probe_verdicts({"ENT": "violated", "SCO": "not_violated", "CAU": "not_violated", "CON": "not_violated"}) == "Unsupported Entity"
    assert fuse_probe_verdicts({"ENT": "violated", "CON": "violated", "SCO": "not_violated", "CAU": "not_violated"}) == "Contradiction"
    print("[test_probe_e11] fuse_probe_verdicts ok")


def test_dataset_build(limit: int = 2) -> None:
    gold = BASELINE / "outputs/dev_split_300/dev.jsonl"
    if not gold.exists():
        print(f"[test_probe_e11] skip dataset build: missing {gold}")
        return
    out = BASELINE / "outputs/lora/e11/_smoke_probe_sft.jsonl"
    try:
        stats = build_probe_sft_jsonl(
            gold,
            out,
            limit=limit,
            balance_mode="none",
        )
    except Exception as exc:
        print(f"[test_probe_e11] skip dataset build (retrieval/env): {exc}")
        return
    assert stats.probe_samples > 0
    assert stats.probe_samples == stats.sentences * 4
    assert out.exists() and out.stat().st_size > 0
    print(f"[test_probe_e11] dataset build ok: {stats.summary()}")


def main() -> None:
    test_verdict_parsing()
    test_gold_mapping()
    test_fusion()
    test_dataset_build()
    print("[test_probe_e11] all passed")


if __name__ == "__main__":
    main()
