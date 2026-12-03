"""API tests. They use a deterministic fake embedder and local storage, so they
run offline in CI with no model downloads and no cloud credentials."""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.embed_store import VectorStore
from src.ingest import Chunk
from src.storage import LocalStorage

API_KEY = "test-key"
HEADERS = {"X-API-Key": API_KEY}


class FakeEmbedder:
    """Bag-of-words hashed into a fixed-size vector, so overlapping words mean
    higher cosine similarity. Good enough to test retrieval wiring."""

    name = "fake:bow-256"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms


@pytest.fixture
def storage(tmp_path):
    return LocalStorage(tmp_path)


@pytest.fixture
def client(storage, monkeypatch):
    monkeypatch.setenv("API_KEY", API_KEY)
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    with TestClient(create_app(storage=storage, embedder=FakeEmbedder())) as c:
        yield c


def _upload(client, *files):
    return client.post(
        "/documents",
        headers=HEADERS,
        files=[("files", (name, body.encode(), "text/plain")) for name, body in files],
    )


def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["chunks"] == 0
    assert r.json()["embedder"] == "fake:bow-256"


def test_api_key_required(client):
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/documents", headers=HEADERS).status_code == 200


def test_ask_before_upload_is_conflict(client):
    r = client.post("/ask", headers=HEADERS, json={"question": "anything at all?"})
    assert r.status_code == 409


def test_upload_and_ask_returns_relevant_source(client):
    r = _upload(
        client,
        ("cats.txt", "Cats are small domesticated felines. Cats purr and sleep a lot."),
        ("rockets.txt", "Rockets burn propellant to produce thrust and reach orbit."),
    )
    assert r.status_code == 201
    assert r.json()["documents"] == ["cats.txt", "rockets.txt"]

    r = client.post("/ask", headers=HEADERS,
                    json={"question": "How do rockets produce thrust?", "k": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "extractive"
    assert body["sources"][0]["source"] == "rockets.txt"


def test_rejects_unsupported_file_type(client):
    r = client.post("/documents", headers=HEADERS,
                    files=[("files", ("evil.exe", b"MZ...", "application/octet-stream"))])
    assert r.status_code == 415


def test_delete_document_reindexes(client):
    _upload(client, ("a.txt", "alpha beta gamma"), ("b.txt", "delta epsilon zeta"))
    r = client.delete("/documents/a.txt", headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["documents"] == ["b.txt"]
    assert client.delete("/documents/a.txt", headers=HEADERS).status_code == 404


def test_index_persists_across_restarts(storage, monkeypatch):
    monkeypatch.setenv("API_KEY", API_KEY)
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    with TestClient(create_app(storage=storage, embedder=FakeEmbedder())) as c:
        _upload(c, ("notes.txt", "Chunk overlap stops answers being split across chunks."))

    with TestClient(create_app(storage=storage, embedder=FakeEmbedder())) as c:
        assert c.get("/health").json()["chunks"] >= 1
        r = c.post("/ask", headers=HEADERS, json={"question": "What does chunk overlap do?"})
        assert r.json()["sources"][0]["source"] == "notes.txt"


def test_saved_index_rejected_if_embedder_changes():
    store = VectorStore(embedder=FakeEmbedder())
    store.build([Chunk(text="hello world", source="a.txt", position=0)])
    index_bytes, meta = store.to_bytes()

    class OtherEmbedder(FakeEmbedder):
        name = "fake:other"

    with pytest.raises(ValueError):
        VectorStore(embedder=OtherEmbedder()).load_bytes(index_bytes, meta)


def test_local_storage_blocks_path_traversal(storage):
    with pytest.raises(ValueError):
        storage.write("../outside.txt", b"x")
