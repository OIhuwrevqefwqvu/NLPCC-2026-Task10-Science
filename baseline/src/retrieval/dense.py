"""Dense retriever using sentence-transformers (BGE + SPECTER)."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from ..evidence_builder import EvidenceDoc
from .types import ScoredDoc

DEFAULT_BGE_MODEL = os.environ.get("BGE_MODEL", "BAAI/bge-small-en-v1.5")
DEFAULT_SPECTER_MODEL = os.environ.get("SPECTER_MODEL", "sentence-transformers/allenai-specter")

_MODEL_CACHE: dict[str, object] = {}


def _load_encoder(model_name: str):
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    from sentence_transformers import SentenceTransformer

    print(f"[dense] loading encoder {model_name}")
    model = SentenceTransformer(model_name, trust_remote_code=True)
    _MODEL_CACHE[model_name] = model
    return model


class DenseRetriever:
    """Encode corpus once, cosine-search per query."""

    def __init__(
        self,
        docs: list[EvidenceDoc],
        model_name: str,
        source_tag: str,
        batch_size: int = 32,
    ):
        self.docs = docs
        self.model_name = model_name
        self.source_tag = source_tag
        self.batch_size = batch_size
        self._embeddings: Optional[np.ndarray] = None

        if docs:
            self._build_index()

    def _build_index(self) -> None:
        model = _load_encoder(self.model_name)
        texts = [d.text for d in self.docs]
        emb = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        self._embeddings = np.asarray(emb, dtype=np.float32)
        print(f"[dense] indexed {len(self.docs)} docs with {self.model_name}")

    @property
    def num_docs(self) -> int:
        return len(self.docs)

    def score_all(self, query: str) -> list[ScoredDoc]:
        if not self.docs or self._embeddings is None:
            return []

        model = _load_encoder(self.model_name)
        q = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]
        scores = self._embeddings @ np.asarray(q, dtype=np.float32)
        return [
            ScoredDoc(doc=self.docs[i], score=float(scores[i]), source=self.source_tag)
            for i in range(len(self.docs))
        ]

    def retrieve(self, query: str, top_k: int = 30) -> list[ScoredDoc]:
        ranked = sorted(self.score_all(query), key=lambda x: x.score, reverse=True)
        return ranked[: min(top_k, len(ranked))]
