#!/usr/bin/env python3
"""Prepare Track 1 train/validation data from the published JSONL source."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


class PrepareError(ValueError):
    """Raised when the source data is invalid."""


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PrepareError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise PrepareError(f"{path}:{line_no}: each JSONL line must be an object")
            records.append(obj)
    return records


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def with_id(record: dict[str, Any], index: int) -> dict[str, Any]:
    if isinstance(record.get("id"), str) and record["id"]:
        return record
    result = dict(record)
    result["id"] = f"track1-{index:06d}"
    return result


def validate_record(record: dict[str, Any], sample_id: str) -> dict[str, Any]:
    claim_text = record.get("claim_text")
    if not isinstance(claim_text, str):
        raise PrepareError(f"{sample_id}: claim_text must be a string")

    evidence_bundle = record.get("evidence_bundle")
    if not isinstance(evidence_bundle, list):
        raise PrepareError(f"{sample_id}: evidence_bundle must be a list")

    sentence_label = record.get("sentence_label")
    if not isinstance(sentence_label, list) or not sentence_label:
        raise PrepareError(f"{sample_id}: sentence_label must be a non-empty list")

    sentences: list[str] = []
    labels: list[str] = []
    for index, item in enumerate(sentence_label, 1):
        if not isinstance(item, dict):
            raise PrepareError(f"{sample_id}: sentence_label[{index}] must be an object")
        sentence = item.get("sentence")
        if not isinstance(sentence, str):
            raise PrepareError(f"{sample_id}: sentence_label[{index}].sentence must be a string")
        types = item.get("types")
        if not isinstance(types, list) or not types:
            raise PrepareError(f"{sample_id}: sentence_label[{index}].types must be a non-empty list")
        label = types[0]
        if not isinstance(label, str):
            raise PrepareError(f"{sample_id}: sentence_label[{index}].types[0] must be a string")
        sentences.append(sentence)
        labels.append(label)

    return {
        "id": sample_id,
        "claim_text": claim_text,
        "sentences": sentences,
        "evidence_bundle": evidence_bundle,
        "labels": labels,
    }


def split_records(records: list[dict[str, Any]], val_split: float, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0.0 <= val_split < 1.0:
        raise PrepareError("val_split must be in [0.0, 1.0)")
    random.Random(seed).shuffle(records)
    split_index = int(len(records) * (1.0 - val_split))
    return records[:split_index], records[split_index:]


def build_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    label_counts: dict[str, int] = {}
    sentence_counts: list[int] = []
    evidence_type_counts: dict[str, int] = {}

    for record in records:
        sentence_counts.append(len(record["sentences"]))
        for label in record["labels"]:
            label_counts[label] = label_counts.get(label, 0) + 1
        for item in record["evidence_bundle"]:
            item_type = item.get("type") if isinstance(item, dict) else None
            if isinstance(item_type, str):
                evidence_type_counts[item_type] = evidence_type_counts.get(item_type, 0) + 1
            else:
                evidence_type_counts["unknown"] = evidence_type_counts.get("unknown", 0) + 1

    return {
        "num_records": len(records),
        "num_sentences": sum(sentence_counts),
        "avg_sentences_per_record": sum(sentence_counts) / len(sentence_counts) if sentence_counts else 0.0,
        "label_counts": label_counts,
        "evidence_type_counts": evidence_type_counts,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare Track 1 train/validation JSONL files.")
    parser.add_argument("--source", required=True, help="Track 1 source JSONL file")
    parser.add_argument("--train-output", required=True, help="Output train JSONL file")
    parser.add_argument("--val-output", required=True, help="Output validation JSONL file")
    parser.add_argument("--stats-output", required=True, help="Output JSON stats file")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/val split")
    parser.add_argument("--limit", type=int, help="Limit the number of source records to use")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    raw_records = load_jsonl(args.source)
    if args.limit is not None:
        raw_records = raw_records[: args.limit]

    prepared_records: list[dict[str, Any]] = []

    for index, record in enumerate(raw_records, 1):
        record_with_id = with_id(record, index)
        validated = validate_record(record_with_id, record_with_id["id"])
        prepared_records.append(validated)

    train_records, val_records = split_records(prepared_records, args.val_split, args.seed)

    write_jsonl(train_records, args.train_output)
    write_jsonl(val_records, args.val_output)
    Path(args.stats_output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.stats_output).open("w", encoding="utf-8") as f:
        json.dump(
            {
                "source": str(Path(args.source).resolve()),
                "train_records": len(train_records),
                "val_records": len(val_records),
                "val_split": args.val_split,
                "seed": args.seed,
                "train_stats": build_stats(train_records),
                "val_stats": build_stats(val_records),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Prepared {len(train_records)} train records and {len(val_records)} val records")
    print(f"train output: {args.train_output}")
    print(f"val output: {args.val_output}")
    print(f"stats output: {args.stats_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
