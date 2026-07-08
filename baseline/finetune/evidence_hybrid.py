"""E5-aligned hybrid retrieval for LoRA dataset / inference."""

from __future__ import annotations

from typing import Literal

from src.data_loader import Track1Record
from src.evidence_builder import EvidenceDoc, flatten_evidence
from src.prompt import select_evidence_for_record
from src.retrieval.hybrid import HybridRetriever

RetrievalProfileName = Literal["legacy", "2026"]


def hybrid_evidence_for_sentence(
    record: Track1Record,
    sentence: str,
    *,
    retriever: HybridRetriever | None = None,
    docs: list[EvidenceDoc] | None = None,
    top_k: int = 5,
    candidate_k: int = 30,
    profile: RetrievalProfileName = "legacy",
) -> tuple[list[EvidenceDoc], HybridRetriever]:
    """Retrieve top-k captions for one sentence; merge with claim text (E5 policy)."""
    if docs is None:
        docs = flatten_evidence(record.evidence_bundle)
    if retriever is None:
        retriever = HybridRetriever(
            docs,
            candidate_k=candidate_k,
            profile=profile,
        )
    retrieved = retriever.retrieve_docs(sentence, top_k=top_k)
    evidence = select_evidence_for_record(docs, retrieved)
    return evidence, retriever
