# 📚 DocChat — Retrieval-Augmented Generation over Your Own Documents

A question-answering app that lets you upload PDFs or text files and ask questions
about them in plain English. Answers are grounded in the actual documents using
**Retrieval-Augmented Generation (RAG)**: semantic search finds the most relevant
passages, and a language model composes an answer *with citations back to the source*.

Built with `sentence-transformers`, `FAISS`, and `Streamlit`.

![Python](https://img.shields.io/badge/python-3.10+-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Why this project?

Large language models hallucinate and know nothing about your private documents.
RAG fixes both problems: instead of relying on the model's memory, we retrieve the
relevant chunks of *your* documents at query time and force the model to answer
only from that evidence.

**Pipeline:**

```
PDFs / .txt  →  chunking  →  embeddings (MiniLM)  →  FAISS index
                                                          ↓
        user question  →  embed  →  top-k retrieval  →  LLM answer + citations
```

## Features

- 📄 Ingests PDF and plain-text documents
- ✂️ Overlapping sliding-window chunking (configurable size/overlap)
- 🔎 Dense retrieval with `all-MiniLM-L6-v2` embeddings + FAISS cosine search
- 🤖 Two answer modes:
  - **LLM mode** — sends retrieved context to the Anthropic API (or any
    OpenAI-compatible endpoint) for a fluent, cited answer
  - **Extractive mode** — no API key needed; returns the best-matching passages
    directly, so the app works fully offline
- 📊 Built-in retrieval evaluation script (hit-rate@k and MRR on a small labelled set)
- 🖥️ Clean Streamlit UI with source-passage display

## Quickstart

```bash
git clone https://github.com/gbuabeng/rag-doc-assistant
cd rag-doc-assistant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# optional — enables fluent LLM answers instead of extractive mode
export ANTHROPIC_API_KEY=sk-...

streamlit run app.py
```

Drop your PDFs in the sidebar (or point it at `sample_docs/`), click **Build index**,
and start asking questions.

## Evaluating retrieval quality

Good RAG portfolios don't just demo — they *measure*. `src/evaluate.py` runs a
small labelled query set against the index and reports:

- **Hit-rate@k** — how often the gold passage appears in the top-k results
- **MRR** — mean reciprocal rank of the gold passage

```bash
python -m src.evaluate --docs sample_docs --queries eval_queries.json
```

Add your own `(question, expected_source)` pairs to `eval_queries.json` as you
grow your document set.

## Project structure

```
├── app.py                  # Streamlit UI (local demo)
├── api/
│   └── main.py             # FastAPI service (cloud)
├── src/
│   ├── ingest.py           # loading + chunking documents
│   ├── embeddings.py       # pluggable embeddings: local MiniLM | Azure OpenAI
│   ├── embed_store.py      # FAISS index + save/load
│   ├── storage.py          # document/index storage: local disk | Azure Blob
│   ├── rag.py              # retrieval + answer generation (Claude | Azure OpenAI | extractive)
│   └── evaluate.py         # hit-rate@k / MRR evaluation
├── tests/                  # pytest suite (runs offline, no cloud needed)
├── infra/
│   ├── main.bicep          # Azure infrastructure as code
│   ├── main.parameters.json
│   ├── setup.sh            # one-time bootstrap + GitHub OIDC
│   └── deploy-local.sh     # deploy from a laptop
├── .github/workflows/      # CI/CD: test → build → deploy → smoke test
├── docs/DEPLOY.md          # step-by-step deployment guide
├── Dockerfile
├── sample_docs/            # tiny demo corpus
├── eval_queries.json       # labelled eval queries
├── requirements.txt        # local app (includes PyTorch for MiniLM)
└── requirements-api.txt    # cloud API (no PyTorch)
```

## Architecture

### Component view

```mermaid
flowchart LR
    subgraph UI["Presentation — Streamlit (app.py)"]
        U[Upload docs + settings]
        Q[Question box]
        A[Answer + cited sources]
    end

    subgraph ING["Ingestion — src/ingest.py"]
        L[Loaders<br/>PDF · TXT · MD]
        N[Whitespace normalisation]
        C[Sentence-aware chunker<br/>500 chars · 100 overlap]
    end

    subgraph IDX["Retrieval — src/embed_store.py"]
        E[Embedder<br/>all-MiniLM-L6-v2]
        F[(FAISS IndexFlatIP<br/>cosine on L2-normalised vectors)]
    end

    subgraph GEN["Generation — src/rag.py"]
        P[Prompt builder<br/>numbered excerpts + grounding rules]
        R{ANTHROPIC_API_KEY set?}
        LLM[Claude API<br/>cited answer]
        X[Extractive fallback<br/>top-k passages]
    end

    subgraph EV["Evaluation — src/evaluate.py"]
        M[Hit-rate@k · MRR]
    end

    U --> L --> N --> C --> E --> F
    Q --> E
    F -- top-k chunks --> P --> R
    R -- yes --> LLM --> A
    R -- no --> X --> A
    F -. labelled queries .-> M
```

### Query sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant VS as VectorStore
    participant RAG as rag.answer_question
    participant LLM as Claude API

    User->>UI: Ask question
    UI->>RAG: answer_question(store, q, k)
    RAG->>VS: search(q, k)
    VS->>VS: embed q (MiniLM, normalised)
    VS-->>RAG: top-k chunks + cosine scores
    alt API key configured
        RAG->>LLM: system rules + numbered excerpts + question
        LLM-->>RAG: answer with [n] citations
    else offline
        RAG->>RAG: format best passages
    end
    RAG-->>UI: Answer(text, sources, mode)
    UI-->>User: Answer + expandable source passages
```

### Architecture decisions

| Concern | Decision | Rationale |
|---|---|---|
| Grounding | System prompt restricts answers to numbered excerpts and requires `[n]` citations | Reduces hallucination and makes every claim traceable |
| Availability | Extractive mode when no API key or network | App degrades gracefully instead of failing |
| Vendor lock-in | LLM call isolated in `_llm_answer()`, model set via `RAG_MODEL` env var | Swap providers or models without touching retrieval |
| Cost | Local CPU embeddings; LLM called once per question with only top-k context | No per-document embedding cost; small prompts |
| Security | API key read from environment, never stored in code or UI state | Standard secret-handling baseline |
| Quality | Retrieval measured separately from generation (hit-rate@k, MRR) | Pinpoints whether failures come from search or the model |

### Path to production

The current build is a single-user, in-memory prototype. The target architecture for a multi-user deployment:

```mermaid
flowchart LR
    Client[Web client] --> API[FastAPI service]
    API --> Auth[Auth / RBAC]
    Blob[(Object storage<br/>raw documents)] --> Worker[Async ingestion worker]
    Queue[[Job queue]] --> Worker
    API --> Queue
    Worker --> VDB[(Managed vector DB<br/>per-tenant namespaces)]
    API --> Hybrid[Hybrid retrieval<br/>BM25 + dense + re-ranker]
    Hybrid --> VDB
    API --> LLM[LLM gateway<br/>rate limits · caching · fallback models]
    API --> Obs[Observability<br/>traces · cost · eval dashboards]
```

| Prototype | Production |
|---|---|
| FAISS in memory, rebuilt per session | Persistent vector DB with per-tenant isolation |
| Synchronous ingestion in the UI | Queue-based workers for large uploads |
| Dense retrieval only | Hybrid BM25 + dense, cross-encoder re-ranking |
| Offline eval script | Continuous evaluation and answer-faithfulness checks in CI |
| Streamlit | API-first backend behind auth, any frontend |

## ☁️ DocChat Cloud: Azure deployment

The same RAG pipeline also runs as a production-style REST API on **Azure Container Apps**, defined entirely as **infrastructure as code (Bicep)** and deployed by **GitHub Actions**.

```mermaid
flowchart LR
    Dev[git push main] --> GHA[GitHub Actions<br/>test · validate Bicep · build]
    GHA -- OIDC, no secrets --> ACR[(Azure Container Registry)]
    GHA -- Bicep deploy --> CA

    Client[Client / curl / UI] -- HTTPS + X-API-Key --> CA[Container Apps<br/>FastAPI · scale 0→1]
    CA -- managed identity --> Blob[(Blob Storage<br/>documents + FAISS index)]
    CA -- managed identity --> AOAI[Azure OpenAI<br/>gpt-4o-mini · text-embedding-3-small]
    CA --> Logs[Log Analytics]
    ACR -- AcrPull via managed identity --> CA
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness + index status |
| `GET /documents` | List indexed documents |
| `POST /documents` | Upload PDF/TXT/MD files and re-index |
| `DELETE /documents/{name}` | Remove a document and re-index |
| `POST /ask` | Question → cited answer + source passages |

**Cloud design decisions**

| Concern | Decision |
|---|---|
| Secrets | Managed identity for Storage, ACR and Azure OpenAI; storage keys and OpenAI keys are **disabled**. GitHub deploys with OIDC federation, so no Azure password is stored anywhere |
| Cost | Scale to zero when idle; Basic ACR; LRS storage; 30-day log retention; slim image without PyTorch |
| Portability | Providers are switched by environment variables: local or Azure Blob storage; MiniLM or Azure OpenAI embeddings; Claude, Azure OpenAI or extractive answers |
| Consistency | Max 1 replica: the FAISS index is rebuilt in-process on each upload and persisted to Blob. Next step for scale: Azure AI Search as a managed vector index |
| Safety | API-key auth, file-type and size limits, no public blob access, TLS 1.2+, non-root container |
| Quality gates | Tests and Bicep validation run on every PR; deploys end with a `/health` smoke test |

➡️ **Deploy it yourself:** see [docs/DEPLOY.md](docs/DEPLOY.md).

**Run the API locally**

```bash
pip install -r requirements.txt -r requirements-api.txt -r requirements-dev.txt
pytest -q                          # offline test suite
uvicorn api.main:app --reload      # http://localhost:8000/docs
```

## Design decisions & trade-offs

- **MiniLM-L6-v2** over larger embedders: 5× faster on CPU with only a small
  quality drop — right trade-off for a laptop-hosted app.
- **Chunk size 500 chars / overlap 100**: small enough for precise retrieval,
  overlap prevents answers being split across chunk boundaries.
- **Cosine similarity via normalised inner product** in FAISS (`IndexFlatIP`).
- **Extractive fallback** keeps the app fully functional (and demoable) with no
  API key or internet access.

## Roadmap

- [ ] Hybrid retrieval (BM25 + dense) with reciprocal rank fusion
- [ ] Cross-encoder re-ranking of the top-20 candidates
- [ ] Hallucination check: verify each answer sentence is entailed by a source chunk
- [x] Docker deployment: Azure Container Apps with Bicep + GitHub Actions
- [ ] Azure AI Search as a managed vector index (multi-replica scaling)

## License

MIT
