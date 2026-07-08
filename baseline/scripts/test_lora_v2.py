#!/usr/bin/env python3
"""Smoke tests for E8 v2 dataset balance + short-reason prompts."""

from __future__ import annotations

import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from finetune.balance import balance_oversample_negatives, label_distribution  # noqa: E402
from finetune.prompts import build_sft_messages, format_short_assistant, parse_short_label  # noqa: E402


def test_short_assistant_parse() -> None:
    label = "Contradiction"
    assistant = format_short_assistant(label)
    assert "Reason:" in assistant and "Label: Contradiction" in assistant
    parsed = parse_short_label(assistant)
    assert parsed == label, parsed
    print("[test] short_assistant_parse ok")


def test_balance() -> None:
    samples = []
    for i in range(100):
        samples.append(
            {
                "id": f"s{i}",
                "messages": [],
                "meta": {"training_label": "Supported"},
            }
        )
    for i, lb in enumerate(
        ["Contradiction", "Unsupported Entity", "Scope Overgeneralization"]
    ):
        samples.append(
            {"id": f"n{i}", "messages": [], "meta": {"training_label": lb}}
        )
    out = balance_oversample_negatives(
        samples, target_per_negative=10, max_supported_ratio=2.0, seed=0
    )
    dist = label_distribution(out)
    assert dist["Contradiction"] == 10
    assert dist["Supported"] <= 60
    print(f"[test] balance ok dist={dist}")


def main() -> None:
    test_short_assistant_parse()
    test_balance()
    msg = build_sft_messages("claim", "sent", [], "Supported", short_reason=True)
    assert msg[-1]["role"] == "assistant"
    assert msg[-1]["content"].startswith("Reason:")
    print("[test] all e8 v2 smoke tests passed")


if __name__ == "__main__":
    main()
