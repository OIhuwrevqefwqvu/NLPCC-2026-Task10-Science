"""Retrieval encoder profiles for reproducible experiments."""

from __future__ import annotations

import os
from dataclasses import dataclass

# HF model ids — override via env BGE_MODEL / SPECTER_MODEL
PROFILES: dict[str, dict[str, str]] = {
    # Historical E5 stack (dev300 Score 0.493)
    "legacy": {
        "bge": "BAAI/bge-small-en-v1.5",
        "specter": "sentence-transformers/allenai-specter",
        "rerank": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    },
    # 2025–2026 recommended sparse–dense hybrid
    "2026": {
        "bge": "BAAI/bge-m3",
        "specter": "allenai/specter2_base",
        "rerank": "BAAI/bge-reranker-v2-m3",
    },
}


@dataclass(frozen=True)
class RetrievalProfile:
    name: str
    bge_model: str
    specter_model: str
    rerank_model: str


def get_profile(name: str | None = None) -> RetrievalProfile:
    profile_name = (
        name
        or os.environ.get("RETRIEVAL_PROFILE", "legacy")
    ).strip().lower()
    if profile_name not in PROFILES:
        known = ", ".join(sorted(PROFILES))
        raise ValueError(f"unknown RETRIEVAL_PROFILE={profile_name!r}; choose: {known}")
    raw = PROFILES[profile_name]
    bge = os.environ.get("BGE_MODEL", raw["bge"])
    specter = os.environ.get("SPECTER_MODEL", raw["specter"])
    rerank = os.environ.get("CROSS_ENCODER_MODEL", raw["rerank"])
    print(
        f"[retrieval] profile={profile_name} bge={bge} specter={specter} rerank={rerank}"
    )
    return RetrievalProfile(
        name=profile_name,
        bge_model=bge,
        specter_model=specter,
        rerank_model=rerank,
    )
