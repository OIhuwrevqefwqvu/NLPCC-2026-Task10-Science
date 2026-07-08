#!/usr/bin/env python3
"""Export SFT JSONL for Branch B LoRA from Track 1 records."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from finetune.dataset_builder import build_sft_jsonl  # noqa: E402

DEFAULT_TRAIN = BASELINE / "outputs" / "dev_split_300" / "train.jsonl"
DEFAULT_DEV = BASELINE / "outputs" / "dev_split_300" / "dev.jsonl"
DEFAULT_OUT_DIR = BASELINE / "outputs" / "lora"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build LoRA SFT dataset (E5-aligned prompts)")
    p.add_argument("--train-input", default=str(DEFAULT_TRAIN))
    p.add_argument("--dev-input", default=str(DEFAULT_DEV))
    p.add_argument("--train-output", default=str(DEFAULT_OUT_DIR / "train_sft.jsonl"))
    p.add_argument("--dev-output", default=str(DEFAULT_OUT_DIR / "dev_sft.jsonl"))
    p.add_argument(
        "--evidence-mode",
        choices=("full_bundle", "text_plus_captions"),
        default="full_bundle",
    )
    p.add_argument("--limit", type=int, default=None, help="Limit records (debug)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[build_lora_dataset] train={args.train_input} -> {args.train_output}")
    build_sft_jsonl(
        args.train_input,
        args.train_output,
        evidence_mode=args.evidence_mode,
        limit=args.limit,
    )
    print(f"[build_lora_dataset] dev={args.dev_input} -> {args.dev_output}")
    build_sft_jsonl(
        args.dev_input,
        args.dev_output,
        evidence_mode=args.evidence_mode,
        limit=args.limit,
    )
    print("[build_lora_dataset] done")


if __name__ == "__main__":
    main()
