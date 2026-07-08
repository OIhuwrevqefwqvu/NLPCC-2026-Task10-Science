#!/usr/bin/env python3
"""Compute simple statistics for Track1 JSONL files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from track1.dataset import load_jsonl
from track1.labels import TRACK1_LABELS


def compute_stats(path: str | Path) -> dict[str, Any]:
    records = load_jsonl(Path(path))
    num_records = len(records)
    num_sentences = 0
    label_counts: dict[str, int] = {label: 0 for label in TRACK1_LABELS}
    for rec in records:
        sentences = rec.get("sentences", [])
        labels = rec.get("labels", [])
        num_sentences += len(sentences)
        for lab in labels:
            label_counts[lab] = label_counts.get(lab, 0) + 1
    return {"num_records": num_records, "num_sentences": num_sentences, "label_counts": label_counts}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stats = compute_stats(args.input)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
