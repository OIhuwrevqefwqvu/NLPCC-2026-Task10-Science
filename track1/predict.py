#!/usr/bin/env python3
"""Predict Track 1 sentence labels from a trained model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from track1.builder import safe_load_tokenizer

from track1.dataset import Track1SentenceDataset, collate_fn
from track1.labels import ID2LABEL


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict Track 1 labels.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def collect_predictions(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[tuple[int, str]]] = {}
    for item in predictions:
        sample_id = item["id"]
        grouped.setdefault(sample_id, []).append((item["sentence_index"], item["label"]))

    results: list[dict[str, Any]] = []
    for sample_id, items in grouped.items():
        items.sort(key=lambda x: x[0])
        labels = [label for _, label in items]
        results.append({"id": sample_id, "labels": labels})
    return results


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    device = torch.device(args.device)

    try:
        tokenizer = safe_load_tokenizer(args.model_dir)
    except Exception as e:
        print(f"Warning: failed to load tokenizer from {args.model_dir}: {e}")
        raise
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)

    dataset = Track1SentenceDataset(args.input, tokenizer, max_length=args.max_length, inference=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model.eval()
    predictions: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds = logits.argmax(dim=-1).cpu().tolist()
            for sample_id, sentence_index, pred in zip(batch["ids"], batch["sentence_indices"], preds):
                label = ID2LABEL[pred]
                predictions.append({"id": sample_id, "sentence_index": sentence_index, "label": label})

    results = collect_predictions(predictions)
    write_jsonl(results, args.output)
    print(f"Wrote {len(results)} predictions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
