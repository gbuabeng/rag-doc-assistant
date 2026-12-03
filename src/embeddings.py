"""Pluggable embedding providers.

``EMBEDDING_PROVIDER`` selects the backend:

- ``local`` (default): sentence-transformers MiniLM on CPU. No API costs, but
  pulls in PyTorch, so it is best for laptops and offline demos.
- ``azure_openai``: an Azure OpenAI embedding deployment. Keeps the container
  image small and moves the compute to a managed service.

Every provider returns L2-normalised float32 vectors, so inner product in
FAISS equals cosine similarity regardless of the backend.
"""

from __future__ import annotations

import os
from typing import Protocol

import numpy as np

DEFAULT_LOCAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class LocalEmbedder:
    """sentence-transformers model running in-process."""

    def __init__(self, model_name: str = DEFAULT_LOCAL_MODEL, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer  # heavy import

        self.name = f"local:{model_name}"
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _normalise(vectors)


class AzureOpenAIEmbedder:
    """Azure OpenAI embedding deployment.

    Authenticates with ``AZURE_OPENAI_API_KEY`` when set, otherwise with
    Microsoft Entra ID (managed identity in Azure, ``az login`` locally).
    """

    def __init__(self, deployment: str | None = None, batch_size: int = 64):
        from openai import AzureOpenAI

        endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
        api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
        self.deployment = deployment or os.environ.get(
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
        self.name = f"azure_openai:{self.deployment}"
        self.batch_size = batch_size

        api_key = os.environ.get("AZURE_OPENAI_API_KEY")
        if api_key:
            self._client = AzureOpenAI(azure_endpoint=endpoint, api_key=api_key,
                                       api_version=api_version)
        else:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider

            token_provider = get_bearer_token_provider(
                DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")
            self._client = AzureOpenAI(azure_endpoint=endpoint,
                                       azure_ad_token_provider=token_provider,
                                       api_version=api_version)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            response = self._client.embeddings.create(model=self.deployment, input=batch)
            vectors.extend(item.embedding for item in response.data)
        return _normalise(np.array(vectors))


def get_embedder(provider: str | None = None) -> Embedder:
    """Build the embedder named by ``provider`` or ``EMBEDDING_PROVIDER``."""
    provider = (provider or os.environ.get("EMBEDDING_PROVIDER", "local")).lower()
    if provider == "local":
        return LocalEmbedder(os.environ.get("LOCAL_EMBEDDING_MODEL", DEFAULT_LOCAL_MODEL))
    if provider == "azure_openai":
        return AzureOpenAIEmbedder()
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {provider!r}")
