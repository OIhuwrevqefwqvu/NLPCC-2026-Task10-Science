"""Shared retrieval types."""

from __future__ import annotations

from dataclasses import dataclass

from ..evidence_builder import EvidenceDoc


@dataclass
class ScoredDoc:
    doc: EvidenceDoc
    score: float
    source: str  # bm25 | bge-m3 | specter | rrf


@dataclass
class RetrievalResult:
    doc: EvidenceDoc
    score: float
    rank: int
    source: str = "unknown"
