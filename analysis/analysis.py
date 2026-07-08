#!/usr/bin/env python3
"""Analysis utilities: confusion matrix, per-class F1, and error case extraction."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from offline_eval.evaluate import TRACK1_LABELS


def confusion_matrix(y_true: Iterable[str], y_pred: Iterable[str], labels: list[str] = TRACK1_LABELS) -> dict[str, dict[str, int]]:
    matrix = {l: {l2: 0 for l2 in labels} for l in labels}
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return matrix


def per_class_f1(y_true: Iterable[str], y_pred: Iterable[str], labels: list[str] = TRACK1_LABELS) -> dict[str, dict[str, float | int]]:
    per = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per[label] = {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
    return per


def save_confusion_csv(matrix: dict[str, dict[str, int]], path: Path) -> None:
    labels = list(matrix.keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] + labels)
        for l in labels:
            row = [l] + [matrix[l][c] for c in labels]
            writer.writerow(row)


def save_per_class_md(per: dict[str, dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("# Per-class metrics\n\n")
        for label, stats in per.items():
            f.write(f"## {label}\n")
            f.write(json.dumps(stats, ensure_ascii=False, indent=2) + "\n\n")


def extract_error_cases(gold_records: list[dict[str, Any]], pred_records: list[dict[str, Any]], out_path: Path) -> None:
    # align by id
    by_id = {p["id"]: p for p in pred_records}
    errors = []
    for g in gold_records:
        sid = g.get("id")
        preds = by_id.get(sid, {}).get("labels", [])
        golds = [opt[0] if isinstance(opt, list) and opt else opt for opt in g.get("sentence_label", [])]
        # ensure lengths
        for i, (gold, pred) in enumerate(zip(golds, preds)):
            if pred not in gold:
                errors.append({"id": sid, "sentence_index": i, "gold": gold, "pred": pred, "claim_sentence": g.get("sentences", [g.get("claim_text")])[i]})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for e in errors:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


__all__ = ["confusion_matrix", "per_class_f1", "save_confusion_csv", "save_per_class_md", "extract_error_cases"]
