"""FAISS vector store over document chunks.

Uses an exact inner-product index over L2-normalised vectors (equivalent to
cosine similarity). The embedding backend is pluggable (see ``embeddings.py``)
and the index can be serialised to bytes, so it can be persisted to local disk
or to cloud object storage between restarts.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import faiss
import numpy as np

from .embeddings import Embedder, get_embedder
from .ingest import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]


class VectorStore:
    """In-memory FAISS store over document chunks."""

    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder or get_embedder()
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[Chunk] = []

    # ------------------------------------------------------------------ build
    def build(self, chunks: list[Chunk]) -> None:
        """Embed all chunks and build the index from scratch."""
        if not chunks:
            raise ValueError("No chunks to index — is the corpus empty?")
        embeddings = self.embedder.embed([c.text for c in chunks]).astype(np.float32)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.chunks = list(chunks)

    @property
    def is_empty(self) -> bool:
        return self.index is None or self.index.ntotal == 0

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    # ----------------------------------------------------------------- search
    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        if self.is_empty:
            raise RuntimeError("Index not built — add documents first.")
        q = self.embedder.embed([query]).astype(np.float32)
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [
            SearchResult(chunk=self.chunks[i], score=float(s))
            for s, i in zip(scores[0], ids[0])
            if i != -1
        ]

    # ------------------------------------------------------------ persistence
    def to_bytes(self) -> tuple[bytes, bytes]:
        """Serialise to (index_bytes, metadata_json_bytes)."""
        if self.is_empty:
            raise RuntimeError("Nothing to save — index is empty.")
        index_bytes = faiss.serialize_index(self.index).tobytes()
        metadata = {
            "embedder": self.embedder.name,
            "chunks": [asdict(c) for c in self.chunks],
        }
        return index_bytes, json.dumps(metadata).encode("utf-8")

    def load_bytes(self, index_bytes: bytes, metadata_bytes: bytes) -> None:
        """Restore a store saved with :meth:`to_bytes`."""
        metadata = json.loads(metadata_bytes.decode("utf-8"))
        if metadata.get("embedder") != self.embedder.name:
            raise ValueError(
                f"Index was built with {metadata.get('embedder')!r} but the current "
                f"embedder is {self.embedder.name!r}; rebuild the index."
            )
        self.index = faiss.deserialize_index(np.frombuffer(index_bytes, dtype=np.uint8))
        self.chunks = [Chunk(**c) for c in metadata["chunks"]]
