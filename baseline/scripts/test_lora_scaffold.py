#!/usr/bin/env python3
"""Smoke test Branch B scaffold without GPU or HF download."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from finetune.config import LoraTrainConfig  # noqa: E402
from finetune.dataset_builder import build_sft_jsonl, record_to_samples  # noqa: E402
from finetune.labels import pick_training_label  # noqa: E402
from src.data_loader import load_jsonl  # noqa: E402
from src.labels import TRACK1_LABELS  # noqa: E402


def test_pick_label() -> None:
    assert pick_training_label(["Supported"]) == "Supported"
    assert pick_training_label(["Supported", "Contradiction"]) == "Contradiction"
    assert pick_training_label([]) == "Unsupported Entity"
    print("[test] pick_training_label ok")


def test_build_sample_format() -> None:
    dev = BASELINE / "outputs" / "dev_split_300" / "dev.jsonl"
    records = load_jsonl(dev)
    samples = record_to_samples(records[0])
    assert len(samples) >= 1
    msg = samples[0]["messages"]
    assert msg[0]["role"] == "system"
    assert msg[1]["role"] == "user"
    assert msg[2]["role"] == "assistant"
    assert msg[2]["content"] in TRACK1_LABELS
    print(f"[test] sample format ok id={samples[0]['id']}")


def test_build_jsonl() -> None:
    out = BASELINE / "outputs" / "lora" / "_test_sft.jsonl"
    stats = build_sft_jsonl(
        BASELINE / "outputs" / "dev_split_300" / "dev.jsonl",
        out,
        limit=2,
    )
    assert stats.sentences > 0
    row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert "messages" in row
    print(f"[test] build_jsonl ok {stats.summary()}")


def test_config_yaml() -> None:
    cfg_path = BASELINE / "finetune" / "configs" / "qwen25_3b_lora.yaml"
    cfg = LoraTrainConfig.from_yaml(cfg_path)
    assert cfg.base_model.startswith("Qwen/")
    assert cfg.lora_r == 16
    print(f"[test] config ok model={cfg.base_model}")


if __name__ == "__main__":
    test_pick_label()
    test_build_sample_format()
    test_build_jsonl()
    test_config_yaml()
    print("[test] all Branch B scaffold tests passed")
