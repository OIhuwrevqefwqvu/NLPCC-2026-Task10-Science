#!/usr/bin/env python3
"""Build E11 guideline-probe SFT JSONL (train3033 / dev300)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
if str(BASELINE) not in sys.path:
    sys.path.insert(0, str(BASELINE))

from finetune.probe_dataset_builder import build_probe_sft_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E11 probe LoRA dataset builder")
    p.add_argument(
        "--train-input",
        default="outputs/dev_split_300/train.jsonl",
    )
    p.add_argument(
        "--dev-input",
        default="outputs/dev_split_300/dev.jsonl",
    )
    p.add_argument(
        "--train-output",
        default="outputs/lora/e11/train_probe_sft.jsonl",
    )
    p.add_argument(
        "--dev-output",
        default="outputs/lora/e11/dev_probe_sft.jsonl",
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--candidate-k", type=int, default=30)
    p.add_argument("--retrieval-profile", choices=("legacy", "2026"), default="legacy")
    p.add_argument(
        "--balance",
        choices=("none", "oversample_violated"),
        default="oversample_violated",
    )
    p.add_argument("--target-violated", type=int, default=120)
    p.add_argument("--max-not-violated-ratio", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="Debug: limit records")
    p.add_argument(
        "--balance-after-retrieval",
        action="store_true",
        help="Balance after hybrid retrieval (slower; default balance-first)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    kwargs = dict(
        evidence_mode="hybrid_top5",
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        retrieval_profile=args.retrieval_profile,
        balance_mode=args.balance,
        balance_before_retrieval=not args.balance_after_retrieval,
        target_violated_per_probe=args.target_violated,
        max_not_violated_ratio=args.max_not_violated_ratio,
        seed=args.seed,
        limit=args.limit,
    )
    print("[e11-build] train ...")
    train_stats = build_probe_sft_jsonl(
        args.train_input,
        args.train_output,
        **kwargs,
    )
    print(f"[e11-build] train done: {train_stats.summary()}")
    print("[e11-build] dev (no balance) ...")
    dev_stats = build_probe_sft_jsonl(
        args.dev_input,
        args.dev_output,
        balance_mode="none",
        **{k: v for k, v in kwargs.items() if k not in ("balance_mode", "balance_before_retrieval")},
    )
    print(f"[e11-build] dev done: {dev_stats.summary()}")


if __name__ == "__main__":
    main()
