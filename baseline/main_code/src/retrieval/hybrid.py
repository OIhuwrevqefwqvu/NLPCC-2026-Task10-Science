"""Hybrid retrieval: BM25 + dense encoders fused via RRF.

Default encoders (E5): BGE-small-en-v1.5 + allenai-specter.
Upgraded stack (E9, planned): BM25 + BGE-M3 + SPECTER2 — see docs/RETRIEVAL_AND_SYSTEM_2026.md.
"""

from __future__ import annotations

from ..evidence_builder import EvidenceDoc
from .bm25 import BM25Retriever
from .dense import DenseRetriever
from .profiles import RetrievalProfile, get_profile
from .types import ScoredDoc


def reciprocal_rank_fusion(
    ranked_lists: list[list[ScoredDoc]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[ScoredDoc]:
    """Merge ranked lists with weighted RRF."""
    if not ranked_lists:
        return []

    if weights is None:
        weights = [1.0] * len(ranked_lists)

    fused: dict[str, tuple[EvidenceDoc, float, str]] = {}
    for retriever_idx, ranked in enumerate(ranked_lists):
        w = weights[retriever_idx]
        for rank, item in enumerate(ranked, start=1):
            doc_id = item.doc.doc_id
            rrf_score = w / (k + rank)
            if doc_id in fused:
                prev_doc, prev_score, prev_sources = fused[doc_id]
                fused[doc_id] = (prev_doc, prev_score + rrf_score, f"{prev_sources}+{item.source}")
            else:
                fused[doc_id] = (item.doc, rrf_score, item.source)

    merged = [
        ScoredDoc(doc=doc, score=score, source=f"rrf({sources})")
        for doc, score, sources in fused.values()
    ]
    return sorted(merged, key=lambda x: x.score, reverse=True)


class HybridRetriever:
    """
    Sentence-level hybrid retriever.

    Pipeline: BM25 + BGE + SPECTER → RRF → top_k
    (defaults via env BGE_MODEL / SPECTER_MODEL; see docs/RETRIEVAL_AND_SYSTEM_2026.md)
    """

    def __init__(
        self,
        docs: list[EvidenceDoc],
        *,
        bge_model: str | None = None,
        specter_model: str | None = None,
        profile: str | None = None,
        use_bm25: bool = True,
        use_bge: bool = True,
        use_specter: bool = True,
        candidate_k: int = 30,
    ):
        self.docs = docs
        self.candidate_k = candidate_k
        self._retrievers: list[tuple[str, object]] = []

        if not docs:
            print("[hybrid] no documents to index")
            return

        prof: RetrievalProfile | None = None
        if bge_model is None or specter_model is None:
            prof = get_profile(profile)

        bge_name = bge_model or (prof.bge_model if prof else "BAAI/bge-small-en-v1.5")
        specter_name = specter_model or (prof.specter_model if prof else "sentence-transformers/allenai-specter")

        if use_bm25:
            self._bm25 = BM25Retriever(docs)
            self._retrievers.append(("bm25", self._bm25))
        if use_bge:
            self._bge = DenseRetriever(docs, bge_name, source_tag="bge")
            self._retrievers.append(("bge", self._bge))
        if use_specter:
            self._specter = DenseRetriever(docs, specter_name, source_tag="specter")
            self._retrievers.append(("specter", self._specter))

        names = [n for n, _ in self._retrievers]
        print(f"[hybrid] ready retrievers={names} docs={len(docs)} candidate_k={candidate_k}")

    @property
    def num_docs(self) -> int:
        return len(self.docs)

    def retrieve(self, query: str, top_k: int = 5) -> list[ScoredDoc]:
        if not self.docs or not self._retrievers:
            return []

        ranked_lists: list[list[ScoredDoc]] = []
        for name, retriever in self._retrievers:
            hits = retriever.retrieve(query, top_k=self.candidate_k)
            ranked_lists.append(hits)
            if hits:
                print(
                    f"[hybrid] {name} top={hits[0].doc.source_type} "
                    f"score={hits[0].score:.4f} query={query[:40]!r}..."
                )

        fused = reciprocal_rank_fusion(ranked_lists)
        return fused[: min(top_k, len(fused))]

    def retrieve_docs(self, query: str, top_k: int = 5) -> list[EvidenceDoc]:
        return [h.doc for h in self.retrieve(query, top_k=top_k)]
