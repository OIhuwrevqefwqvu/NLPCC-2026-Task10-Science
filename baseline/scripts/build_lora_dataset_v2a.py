#!/usr/bin/env python3
"""E8 v2a: full bundle + balance-first + label-only (fix collapse before Hybrid)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from finetune.dataset_builder import build_sft_jsonl  # noqa: E402

DEFAULT_TRAIN = BASELINE / "outputs" / "dev_split_300" / "train.jsonl"
DEFAULT_DEV = BASELINE / "outputs" / "dev_split_300" / "dev.jsonl"
DEFAULT_OUT = BASELINE / "outputs" / "lora" / "v2a"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build E8 v2a LoRA SFT dataset")
    p.add_argument("--train-input", default=str(DEFAULT_TRAIN))
    p.add_argument("--dev-input", default=str(DEFAULT_DEV))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument(
        "--balance",
        choices=("none", "oversample_negatives"),
        default="oversample_negatives",
    )
    p.add_argument("--target-per-negative", type=int, default=150)
    p.add_argument("--max-supported-ratio", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    train_out = out / "train_sft.jsonl"
    dev_out = out / "dev_sft.jsonl"

    print(
        f"[build_lora_v2a] full_bundle balance_first=True "
        f"label_only=True balance={args.balance}"
    )
    build_sft_jsonl(
        args.train_input,
        train_out,
        evidence_mode="full_bundle",
        short_reason=False,
        balance_mode=args.balance,
        balance_before_retrieval=True,
        target_per_negative=args.target_per_negative,
        max_supported_ratio=args.max_supported_ratio,
        seed=args.seed,
        limit=args.limit,
    )
    build_sft_jsonl(
        args.dev_input,
        dev_out,
        evidence_mode="full_bundle",
        short_reason=False,
        balance_mode="none",
        balance_before_retrieval=False,
        limit=args.limit,
    )
    print(f"[build_lora_v2a] done -> {out}")


if __name__ == "__main__":
    main()
