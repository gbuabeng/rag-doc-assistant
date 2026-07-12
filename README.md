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
git clone https://github.com/<you>/rag-doc-assistant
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
├── app.py                  # Streamlit UI
├── src/
│   ├── ingest.py           # loading + chunking documents
│   ├── embed_store.py      # embedding model + FAISS index
│   ├── rag.py              # retrieval + answer generation
│   └── evaluate.py         # hit-rate@k / MRR evaluation
├── sample_docs/            # tiny demo corpus
├── eval_queries.json       # labelled eval queries
└── requirements.txt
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
- [ ] Docker deployment

## License

MIT
