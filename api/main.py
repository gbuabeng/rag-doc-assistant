"""DocChat Cloud — REST API for retrieval-augmented question answering.

Run locally:   uvicorn api.main:app --reload
Docs:          http://localhost:8000/docs

Endpoints
---------
GET  /health        liveness + index status (no auth)
GET  /documents     list indexed documents
POST /documents     upload PDF / TXT / MD files and re-index
DELETE /documents/{name}   remove a document and re-index
POST /ask           ask a question, get a cited answer + sources

All endpoints except /health require the ``X-API-Key`` header when the
``API_KEY`` environment variable is set.
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Security, UploadFile
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from src.embed_store import VectorStore
from src.embeddings import Embedder, get_embedder
from src.ingest import SUPPORTED_SUFFIXES, chunk_text, load_document_bytes
from src.rag import answer_question, llm_provider
from src.storage import DOCS_PREFIX, INDEX_KEY, META_KEY, Storage, get_storage

log = logging.getLogger("docchat")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "100"))
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "10"))


# ------------------------------------------------------------------ schemas
class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    k: int = Field(4, ge=1, le=10)


class Source(BaseModel):
    source: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    mode: str
    sources: list[Source]


class DocumentsResponse(BaseModel):
    documents: list[str]
    chunks: int


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int
    embedder: str
    llm_provider: str


# ------------------------------------------------------------------ service
class DocChatService:
    """Owns the storage backend and the in-memory index.

    Writes are serialised with a lock; the whole index is rebuilt on every
    change, which keeps the design simple and consistent for small corpora.
    """

    def __init__(self, storage: Storage, embedder: Embedder):
        self.storage = storage
        self.store = VectorStore(embedder=embedder)
        self._lock = threading.Lock()

    def load_or_rebuild(self) -> None:
        index_bytes = self.storage.read(INDEX_KEY)
        meta_bytes = self.storage.read(META_KEY)
        if index_bytes and meta_bytes:
            try:
                self.store.load_bytes(index_bytes, meta_bytes)
                log.info("Loaded index: %d chunks", len(self.store.chunks))
                return
            except ValueError as exc:  # e.g. embedder changed
                log.warning("Saved index unusable (%s); rebuilding", exc)
        self.rebuild()

    def rebuild(self) -> None:
        with self._lock:
            chunks = []
            for name in self.storage.list_documents():
                data = self.storage.read(DOCS_PREFIX + name)
                if data is None:
                    continue
                text = load_document_bytes(name, data)
                chunks.extend(chunk_text(text, source=name,
                                         chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP))
            if not chunks:
                self.store.index, self.store.chunks = None, []
                self.storage.delete(INDEX_KEY)
                self.storage.delete(META_KEY)
                log.info("No documents — index cleared")
                return
            self.store.build(chunks)
            index_bytes, meta_bytes = self.store.to_bytes()
            self.storage.write(INDEX_KEY, index_bytes)
            self.storage.write(META_KEY, meta_bytes)
            log.info("Rebuilt index: %d chunks from %d documents",
                     len(chunks), len(self.store.sources))


# ---------------------------------------------------------------------- auth
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Security(api_key_header)) -> None:
    expected = os.environ.get("API_KEY")
    if not expected:
        return  # auth disabled (local development)
    if not key or not secrets.compare_digest(key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ----------------------------------------------------------------------- app
def create_app(storage: Storage | None = None, embedder: Embedder | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service = DocChatService(storage or get_storage(), embedder or get_embedder())
        service.load_or_rebuild()
        app.state.service = service
        if not os.environ.get("API_KEY"):
            log.warning("API_KEY not set — authentication is DISABLED")
        yield

    app = FastAPI(
        title="DocChat Cloud",
        version="1.0.0",
        description="Retrieval-augmented question answering over your own documents.",
        lifespan=lifespan,
    )

    def service() -> DocChatService:
        return app.state.service

    @app.get("/health", response_model=HealthResponse)
    def health(svc: DocChatService = Depends(service)):
        return HealthResponse(
            status="ok",
            documents=len(svc.store.sources),
            chunks=len(svc.store.chunks),
            embedder=svc.store.embedder.name,
            llm_provider=llm_provider(),
        )

    @app.get("/documents", response_model=DocumentsResponse,
             dependencies=[Depends(require_api_key)])
    def list_documents(svc: DocChatService = Depends(service)):
        return DocumentsResponse(documents=svc.storage.list_documents(),
                                 chunks=len(svc.store.chunks))

    @app.post("/documents", response_model=DocumentsResponse, status_code=201,
              dependencies=[Depends(require_api_key)])
    async def upload_documents(files: list[UploadFile] = File(...),
                               svc: DocChatService = Depends(service)):
        staged: list[tuple[str, bytes]] = []
        for upload in files:
            name = Path(upload.filename or "").name
            if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
                raise HTTPException(415, f"{name or 'file'}: only PDF, TXT and MD are supported")
            data = await upload.read()
            if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
                raise HTTPException(413, f"{name}: larger than {MAX_UPLOAD_MB:g} MB")
            try:
                if not load_document_bytes(name, data):
                    raise HTTPException(422, f"{name}: no extractable text")
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(422, f"{name}: could not be read ({type(exc).__name__})")
            staged.append((name, data))

        for name, data in staged:
            svc.storage.write(DOCS_PREFIX + name, data)
        svc.rebuild()
        return DocumentsResponse(documents=svc.storage.list_documents(),
                                 chunks=len(svc.store.chunks))

    @app.delete("/documents/{name}", response_model=DocumentsResponse,
                dependencies=[Depends(require_api_key)])
    def delete_document(name: str, svc: DocChatService = Depends(service)):
        name = Path(name).name
        if name not in svc.storage.list_documents():
            raise HTTPException(404, f"{name} not found")
        svc.storage.delete(DOCS_PREFIX + name)
        svc.rebuild()
        return DocumentsResponse(documents=svc.storage.list_documents(),
                                 chunks=len(svc.store.chunks))

    @app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)])
    def ask(req: AskRequest, svc: DocChatService = Depends(service)):
        if svc.store.is_empty:
            raise HTTPException(409, "No documents indexed yet — upload some first.")
        answer = answer_question(svc.store, req.question, k=req.k)
        return AskResponse(
            answer=answer.text,
            mode=answer.mode,
            sources=[Source(source=r.chunk.source, score=round(r.score, 4), text=r.chunk.text)
                     for r in answer.sources],
        )

    return app


app = create_app()
