"""Retrieve candidates and optionally cross-encoder rerank."""

from __future__ import annotations

from typing import Optional, Protocol

from ..evidence_builder import EvidenceDoc
from ..rerank.cross_encoder import CrossEncoderReranker, RerankResult
from ..retrieval.types import ScoredDoc


class ScoredRetriever(Protocol):
    def retrieve(self, query: str, top_k: int = 30) -> list[ScoredDoc]: ...


def retrieve_candidates(
    retriever: ScoredRetriever,
    query: str,
    candidate_k: int,
) -> list[ScoredDoc]:
    return retriever.retrieve(query, top_k=candidate_k)


def retrieve_with_rerank(
    retriever: ScoredRetriever,
    query: str,
    *,
    candidate_k: int = 30,
    top_k: int = 5,
    reranker: Optional[CrossEncoderReranker] = None,
) -> tuple[list[EvidenceDoc], list[RerankResult]]:
    candidates = retrieve_candidates(retriever, query, candidate_k)
    if not candidates:
        return [], []

    if reranker is None:
        docs = [c.doc for c in candidates[:top_k]]
        pseudo = [
            RerankResult(doc=c, rerank_score=c.score, rank=i + 1)
            for i, c in enumerate(candidates[:top_k])
        ]
        return docs, pseudo

    docs, results = reranker.rerank_docs(query, candidates, top_k=top_k)
    return docs, results
