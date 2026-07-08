#!/usr/bin/env python3
"""Build/validate dataset pipeline for Track1.

Checks JSONL -> examples correctness and optionally verifies tokenization
and DataLoader behavior when a tokenizer is available.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from track1.dataset import load_jsonl, Track1SentenceDataset, collate_fn
from track1.labels import TRACK1_LABELS, LABEL2ID


def structural_check(path: str | Path) -> dict[str, Any]:
    records = load_jsonl(Path(path))
    num_records = len(records)
    num_sentences = 0
    label_counts: dict[str, int] = {label: 0 for label in TRACK1_LABELS}
    for rec in records:
        sid = rec.get("id")
        assert isinstance(sid, str), f"record missing id or id not string: {rec}"
        sentences = rec.get("sentences")
        assert isinstance(sentences, list), f"{sid}: sentences must be a list"
        labels = rec.get("labels")
        assert isinstance(labels, list), f"{sid}: labels must be a list"
        assert len(labels) == len(sentences), f"{sid}: labels/sentences length mismatch"
        for lab in labels:
            assert lab in LABEL2ID, f"{sid}: unknown label {lab!r}"
            label_counts[lab] = label_counts.get(lab, 0) + 1
        num_sentences += len(sentences)
    return {
        "num_records": num_records,
        "num_sentences": num_sentences,
        "label_counts": label_counts,
    }


def tokenization_check(path: str | Path, tokenizer_name: str | None, batch_size: int, max_length: int) -> None:
    if tokenizer_name is None:
        print("No tokenizer provided; skipping tokenization/DataLoader check.")
        return
    from track1.builder import safe_load_tokenizer

    tokenizer = safe_load_tokenizer(tokenizer_name)
    ds = Track1SentenceDataset(path, tokenizer, max_length=max_length, inference=False, separate_claim_evidence=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    # iterate one batch
    it = iter(loader)
    batch = next(it)
    print("Batch keys:", list(batch.keys()))
    print("input_ids.shape:", batch["input_ids"].shape)
    if "labels" in batch:
        print("labels.shape:", batch["labels"].shape)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate Track1 dataset pipeline.")
    p.add_argument("--input", required=True, help="input JSONL file (train/val)")
    p.add_argument("--tokenizer", required=False, help="(optional) tokenizer name/path to validate tokenization")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stats = structural_check(args.input)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    tokenization_check(args.input, args.tokenizer, args.batch_size, args.max_length)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
