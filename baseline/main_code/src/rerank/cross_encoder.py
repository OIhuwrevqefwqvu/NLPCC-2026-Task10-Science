"""Cross-encoder reranking over retrieval candidates."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from ..retrieval.types import ScoredDoc

DEFAULT_CROSS_ENCODER = os.environ.get(
    "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

_MODEL: object | None = None


@dataclass
class RerankResult:
    doc: ScoredDoc
    rerank_score: float
    rank: int


def _load_cross_encoder(model_name: str):
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    from sentence_transformers import CrossEncoder

    print(f"[rerank] loading cross-encoder {model_name}")
    _MODEL = CrossEncoder(model_name)
    return _MODEL


class CrossEncoderReranker:
    """Score (query, document) pairs and return top-k by relevance."""

    def __init__(self, model_name: str = DEFAULT_CROSS_ENCODER, batch_size: int = 16):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            self._model = _load_cross_encoder(self.model_name)

    def rerank(
        self,
        query: str,
        candidates: list[ScoredDoc],
        top_k: int = 5,
    ) -> list[RerankResult]:
        if not candidates:
            return []

        self._ensure_model()
        pairs = [(query, c.doc.text) for c in candidates]
        scores = self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )
        k = min(top_k, len(ranked))
        results = [
            RerankResult(doc=item, rerank_score=float(score), rank=i + 1)
            for i, (item, score) in enumerate(ranked[:k])
        ]
        if results:
            print(
                f"[rerank] query={query[:40]!r}... "
                f"top_score={results[0].rerank_score:.4f} "
                f"type={results[0].doc.doc.source_type}"
            )
        return results

    def rerank_docs(
        self,
        query: str,
        candidates: list[ScoredDoc],
        top_k: int = 5,
    ) -> tuple[list, list[RerankResult]]:
        """Return (evidence docs, full rerank results with scores)."""
        results = self.rerank(query, candidates, top_k=top_k)
        docs = [r.doc.doc for r in results]
        return docs, results
