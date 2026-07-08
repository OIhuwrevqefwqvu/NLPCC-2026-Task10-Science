#!/usr/bin/env python3
"""Quick retrieval sanity check (no LLM)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_DIR))

from src.data_loader import load_jsonl  # noqa: E402
from src.evidence_builder import flatten_evidence  # noqa: E402
from src.retrieval.hybrid import HybridRetriever  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=str(BASELINE_DIR.parent / "data/traindev-track-1.jsonl"))
    p.add_argument("--index", type=int, default=0, help="Record index to inspect")
    p.add_argument("--sentence-index", type=int, default=0)
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()

    records = load_jsonl(args.input)
    record = records[args.index]
    sent = record.sentences[args.sentence_index].sentence
    docs = flatten_evidence(record.evidence_bundle)
    retriever = HybridRetriever(docs)

    print(f"id={record.id}")
    print(f"sentence={sent[:120]}...")
    hits = retriever.retrieve(sent, top_k=args.top_k)
    for i, h in enumerate(hits, 1):
        print(f"\n--- rank {i} score={h.score:.5f} source={h.source} type={h.doc.source_type}")
        print(h.doc.text[:300])


if __name__ == "__main__":
    main()
