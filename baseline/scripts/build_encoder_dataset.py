#!/usr/bin/env python3
"""E9: Build encoder classifier dataset (Hybrid top-5 + optional balance)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from encoder.dataset_builder import build_encoder_jsonl  # noqa: E402

DEFAULT_TRAIN = BASELINE / "outputs" / "dev_split_300" / "train.jsonl"
DEFAULT_DEV = BASELINE / "outputs" / "dev_split_300" / "dev.jsonl"
DEFAULT_OUT = BASELINE / "outputs" / "encoder" / "v1"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build E9 encoder JSONL")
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
    train_out = out / "train.jsonl"
    dev_out = out / "dev.jsonl"

    print(
        f"[build_encoder] hybrid_top5 balance_first=True balance={args.balance}"
    )
    build_encoder_jsonl(
        args.train_input,
        train_out,
        balance_mode=args.balance,
        balance_before_retrieval=True,
        target_per_negative=args.target_per_negative,
        max_supported_ratio=args.max_supported_ratio,
        seed=args.seed,
        limit=args.limit,
    )
    build_encoder_jsonl(
        args.dev_input,
        dev_out,
        balance_mode="none",
        balance_before_retrieval=False,
        limit=args.limit,
    )
    print(f"[build_encoder] done -> {out}")


if __name__ == "__main__":
    main()
