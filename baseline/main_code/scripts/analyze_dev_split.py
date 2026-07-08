#!/usr/bin/env python3
"""Compare dev300 / train3033 / full traindev label and structure distributions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

TRACK1_LABELS = [
    "Supported",
    "Unsupported Causal Mechanistic",
    "Unsupported Entity",
    "Scope Overgeneralization",
    "Contradiction",
]


def analyze(path: Path) -> dict:
    records = [json.loads(line) for line in path.open() if line.strip()]
    label_counts: Counter[str] = Counter()
    multi_label = 0
    neg_sentences = 0
    sents_per_claim: list[int] = []
    bundle_sizes: list[int] = []
    flat_docs: list[int] = []

    for record in records:
        sentence_label = record.get("sentence_label") or []
        sents_per_claim.append(len(sentence_label))
        for item in sentence_label:
            if not isinstance(item, dict):
                continue
            types = item.get("types") or []
            if len(types) > 1:
                multi_label += 1
            if any(t != "Supported" for t in types):
                neg_sentences += 1
            for label in types:
                label_counts[label] += 1

        bundle = record.get("evidence_bundle") or []
        bundle_sizes.append(len(bundle))
        docs = 0
        for item in bundle:
            ev_type = (item.get("type") or "").lower()
            if ev_type == "text":
                value = item.get("text")
            elif ev_type == "image":
                value = item.get("image_caption")
            elif ev_type == "table":
                value = item.get("table_caption")
            else:
                value = None
            if isinstance(value, list):
                docs += sum(1 for v in value if isinstance(v, str) and v.strip())
            elif isinstance(value, str) and value.strip():
                docs += 1
        flat_docs.append(docs)

    n_claims = len(records)
    n_sents = sum(sents_per_claim)
    total_labels = sum(label_counts.values())
    return {
        "path": str(path),
        "claims": n_claims,
        "sentences": n_sents,
        "multi_label_sentences": multi_label,
        "neg_sentences": neg_sentences,
        "neg_sentence_rate": neg_sentences / n_sents if n_sents else 0.0,
        "avg_sents_per_claim": n_sents / n_claims if n_claims else 0.0,
        "avg_bundle_items": sum(bundle_sizes) / n_claims if n_claims else 0.0,
        "avg_flat_docs": sum(flat_docs) / n_claims if n_claims else 0.0,
        "bundle_le2_pct": sum(1 for x in bundle_sizes if x <= 2) / n_claims * 100 if n_claims else 0.0,
        "label_counts": dict(label_counts),
        "label_pct": {
            lb: label_counts.get(lb, 0) / total_labels * 100 if total_labels else 0.0
            for lb in TRACK1_LABELS
        },
    }


def print_report(name: str, stats: dict) -> None:
    print(f"\n=== {name} ===")
    print(f"path: {stats['path']}")
    print(f"claims={stats['claims']} sentences={stats['sentences']}")
    print(f"avg_sents/claim={stats['avg_sents_per_claim']:.2f}")
    print(f"neg_sentence_rate={stats['neg_sentence_rate']*100:.2f}% multi_label={stats['multi_label_sentences']}")
    print(
        f"avg_bundle={stats['avg_bundle_items']:.2f} "
        f"avg_flat_docs={stats['avg_flat_docs']:.2f} "
        f"bundle<=2={stats['bundle_le2_pct']:.1f}%"
    )
    print("label %:")
    for lb in TRACK1_LABELS:
        count = stats["label_counts"].get(lb, 0)
        print(f"  {lb}: {count} ({stats['label_pct'][lb]:.2f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze dev split representativeness")
    parser.add_argument(
        "--full",
        default="../data/traindev-track-1.jsonl",
        help="Full traindev JSONL",
    )
    parser.add_argument(
        "--dev",
        default="outputs/dev_split_300/dev.jsonl",
        help="Dev split JSONL",
    )
    parser.add_argument(
        "--train",
        default="outputs/dev_split_300/train.jsonl",
        help="Train split JSONL",
    )
    args = parser.parse_args()

    full = analyze(Path(args.full))
    dev = analyze(Path(args.dev))
    train = analyze(Path(args.train))

    for name, stats in [("full_traindev", full), ("dev300", dev), ("train3033", train)]:
        print_report(name, stats)

    print("\n=== dev300 vs full: label rate ratio ===")
    for lb in TRACK1_LABELS:
        full_rate = full["label_pct"][lb] / 100
        dev_rate = dev["label_pct"][lb] / 100
        ratio = dev_rate / full_rate if full_rate else 0.0
        print(f"  {lb}: dev={dev_rate*100:.2f}% full={full_rate*100:.2f}% ratio={ratio:.2f}x")


if __name__ == "__main__":
    main()
