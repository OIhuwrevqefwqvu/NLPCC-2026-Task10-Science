"""BM25 sparse retriever."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from ..evidence_builder import EvidenceDoc
from .types import ScoredDoc


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    def __init__(self, docs: list[EvidenceDoc]):
        self.docs = docs
        self._corpus_tokens = [tokenize(d.text) for d in docs]
        self._bm25 = BM25Okapi(self._corpus_tokens) if docs else None

    @property
    def num_docs(self) -> int:
        return len(self.docs)

    def score_all(self, query: str) -> list[ScoredDoc]:
        if not self.docs or self._bm25 is None:
            return []

        tokens = tokenize(query)
        if not tokens:
            return [ScoredDoc(doc=d, score=0.0, source="bm25") for d in self.docs]

        scores = self._bm25.get_scores(tokens)
        return [
            ScoredDoc(doc=self.docs[i], score=float(scores[i]), source="bm25")
            for i in range(len(self.docs))
        ]

    def retrieve(self, query: str, top_k: int = 30) -> list[ScoredDoc]:
        ranked = sorted(self.score_all(query), key=lambda x: x.score, reverse=True)
        return ranked[: min(top_k, len(ranked))]
