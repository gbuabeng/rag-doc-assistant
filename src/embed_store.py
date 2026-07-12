"""Embedding model + FAISS vector store.

Uses sentence-transformers MiniLM for embeddings and an exact inner-product
FAISS index over L2-normalised vectors (equivalent to cosine similarity).
"""

from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .ingest import Chunk

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]


class VectorStore:
    """In-memory FAISS store over document chunks."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[Chunk] = []

    # ------------------------------------------------------------------ build
    def build(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        """Embed all chunks and build the index."""
        if not chunks:
            raise ValueError("No chunks to index — is the corpus folder empty?")
        self.chunks = chunks
        embeddings = self.model.encode(
            [c.text for c in chunks],
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    # ----------------------------------------------------------------- search
    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        if self.index is None:
            raise RuntimeError("Index not built — call build() first.")
        q = self.model.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [
            SearchResult(chunk=self.chunks[i], score=float(s))
            for s, i in zip(scores[0], ids[0])
            if i != -1
        ]
