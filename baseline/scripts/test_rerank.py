#!/usr/bin/env python3
"""Compare retrieval vs rerank on one sentence (no LLM)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINE_DIR))

from src.data_loader import load_jsonl  # noqa: E402
from src.evidence_builder import flatten_evidence  # noqa: E402
from src.pipeline.retrieve_rerank import retrieve_with_rerank  # noqa: E402
from src.rerank.cross_encoder import CrossEncoderReranker  # noqa: E402
from src.retrieval.hybrid import HybridRetriever  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=str(BASELINE_DIR.parent / "data/traindev-track-1.jsonl"))
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--sentence-index", type=int, default=2)
    p.add_argument("--candidate-k", type=int, default=30)
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()

    record = load_jsonl(args.input)[args.index]
    sent = record.sentences[args.sentence_index].sentence
    docs = flatten_evidence(record.evidence_bundle)
    retriever = HybridRetriever(docs, candidate_k=args.candidate_k)
    reranker = CrossEncoderReranker()

    print(f"id={record.id}\nsentence={sent[:120]}...\n")

    before = retriever.retrieve(sent, top_k=args.top_k)
    print("=== Before rerank (hybrid top-5) ===")
    for i, h in enumerate(before, 1):
        print(f"{i}. rrf={h.score:.5f} | {h.doc.text[:100]}...")

    _, after = retrieve_with_rerank(
        retriever, sent, candidate_k=args.candidate_k, top_k=args.top_k, reranker=reranker
    )
    print("\n=== After cross-encoder rerank ===")
    for r in after:
        print(f"{r.rank}. ce={r.rerank_score:.4f} | {r.doc.doc.text[:100]}...")


if __name__ == "__main__":
    main()
