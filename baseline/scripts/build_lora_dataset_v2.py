#!/usr/bin/env python3
"""E8 v2: Hybrid retrieval + balanced sampling + short-reason SFT JSONL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE))

from src.utils.torch_compat import patch_torch_load_for_local_models  # noqa: E402

patch_torch_load_for_local_models()

from finetune.dataset_builder import build_sft_jsonl  # noqa: E402

DEFAULT_TRAIN = BASELINE / "outputs" / "dev_split_300" / "train.jsonl"
DEFAULT_DEV = BASELINE / "outputs" / "dev_split_300" / "dev.jsonl"
DEFAULT_OUT = BASELINE / "outputs" / "lora" / "v2"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build E8 v2 LoRA SFT dataset")
    p.add_argument("--train-input", default=str(DEFAULT_TRAIN))
    p.add_argument("--dev-input", default=str(DEFAULT_DEV))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--candidate-k", type=int, default=30)
    p.add_argument("--retrieval-profile", choices=("legacy", "2026"), default="legacy")
    p.add_argument(
        "--balance",
        choices=("none", "oversample_negatives"),
        default="oversample_negatives",
        help="Train-only resampling (dev always none)",
    )
    p.add_argument("--target-per-negative", type=int, default=150)
    p.add_argument("--max-supported-ratio", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="Limit records (debug)")
    p.add_argument("--no-short-reason", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    train_out = out / "train_sft.jsonl"
    dev_out = out / "dev_sft.jsonl"
    short_reason = not args.no_short_reason

    print(
        f"[build_lora_v2] hybrid_top5 profile={args.retrieval_profile} "
        f"short_reason={short_reason} balance={args.balance} "
        f"balance_before_retrieval=True"
    )
    build_sft_jsonl(
        args.train_input,
        train_out,
        evidence_mode="hybrid_top5",
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        retrieval_profile=args.retrieval_profile,
        short_reason=short_reason,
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
        evidence_mode="hybrid_top5",
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        retrieval_profile=args.retrieval_profile,
        short_reason=short_reason,
        balance_mode="none",
        limit=args.limit,
    )
    print(f"[build_lora_v2] done -> {out}")


if __name__ == "__main__":
    main()
