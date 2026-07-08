"""Backward-compatible BM25 retriever (prefer src.retrieval)."""

from __future__ import annotations

from .evidence_builder import EvidenceDoc
from .retrieval.bm25 import BM25Retriever as _BM25
from .retrieval.types import RetrievalResult


class BM25Retriever:
    """Legacy wrapper around retrieval.bm25.BM25Retriever."""

    def __init__(self, docs: list[EvidenceDoc]):
        self._inner = _BM25(docs)
        self.docs = docs
        print(f"[retriever] indexed {len(docs)} documents")

    @property
    def num_docs(self) -> int:
        return self._inner.num_docs

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        hits = self._inner.retrieve(query, top_k=top_k)
        return [
            RetrievalResult(doc=h.doc, score=h.score, rank=i + 1, source=h.source)
            for i, h in enumerate(hits)
        ]

    def retrieve_docs(self, query: str, top_k: int = 5) -> list[EvidenceDoc]:
        return [h.doc for h in self.retrieve(query, top_k=top_k)]
