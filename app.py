"""DocChat — Streamlit UI for RAG question answering.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from src.embed_store import VectorStore
from src.ingest import chunk_text, load_corpus, load_document
from src.rag import answer_question, llm_provider

st.set_page_config(page_title="DocChat — RAG over your documents", page_icon="📚")

st.title("📚 DocChat")
st.caption("Ask questions about your own documents — answers grounded in retrieved passages.")

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1 · Documents")
    uploaded = st.file_uploader(
        "Upload PDF / TXT / MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    use_samples = st.checkbox("Also include sample_docs/", value=not uploaded)

    st.header("2 · Settings")
    chunk_size = st.slider("Chunk size (chars)", 200, 1200, 500, step=50)
    overlap = st.slider("Chunk overlap", 0, 300, 100, step=25)
    top_k = st.slider("Passages to retrieve (k)", 1, 10, 4)

    provider = llm_provider()
    if provider == "extractive":
        st.info("Extractive mode (set ANTHROPIC_API_KEY or LLM_PROVIDER for fluent answers)")
    else:
        st.success(f"LLM mode: {provider}")

    build = st.button("🔨 Build index", type="primary", use_container_width=True)

# --------------------------------------------------------------- build index
if build:
    chunks = []
    if uploaded:
        with tempfile.TemporaryDirectory() as tmp:
            for file in uploaded:
                path = Path(tmp) / file.name
                path.write_bytes(file.getvalue())
                text = load_document(path)
                chunks.extend(chunk_text(text, source=file.name,
                                         chunk_size=chunk_size, overlap=overlap))
    if use_samples and Path("sample_docs").exists():
        chunks.extend(load_corpus("sample_docs", chunk_size=chunk_size, overlap=overlap))

    if not chunks:
        st.error("No documents found — upload files or enable sample_docs.")
    else:
        with st.spinner(f"Embedding {len(chunks)} chunks…"):
            store = VectorStore()
            store.build(chunks)
        st.session_state["store"] = store
        st.success(f"Index built: {len(chunks)} chunks from "
                   f"{len({c.source for c in chunks})} document(s).")

# -------------------------------------------------------------------- ask UI
store = st.session_state.get("store")

question = st.text_input("Ask a question about your documents",
                         placeholder="e.g. What does the report say about model evaluation?")

if question:
    if store is None:
        st.warning("Build the index first (sidebar).")
    else:
        with st.spinner("Retrieving and answering…"):
            answer = answer_question(store, question, k=top_k)

        st.markdown(answer.text)

        if answer.mode != "extractive":
            with st.expander("📄 Source passages"):
                for i, r in enumerate(answer.sources, 1):
                    st.markdown(f"**[{i}] {r.chunk.source}** — similarity {r.score:.2f}")
                    st.markdown(f"> {r.chunk.text}")
