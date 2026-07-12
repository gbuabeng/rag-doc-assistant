"""Retrieval-augmented answer generation.

Two modes:
- LLM mode: sends retrieved context to the Anthropic API for a fluent,
  citation-grounded answer (requires ANTHROPIC_API_KEY).
- Extractive mode: returns the top passages directly — fully offline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .embed_store import SearchResult, VectorStore

SYSTEM_PROMPT = """You are a careful assistant answering questions strictly from \
the provided document excerpts. Rules:
- Answer ONLY from the excerpts. If they don't contain the answer, say so plainly.
- Cite sources inline like [1], [2] matching the excerpt numbers.
- Be concise. Do not invent information."""


@dataclass
class Answer:
    text: str
    sources: list[SearchResult] = field(default_factory=list)
    mode: str = "extractive"


def _format_context(results: list[SearchResult]) -> str:
    blocks = []
    for i, r in enumerate(results, 1):
        blocks.append(f"[{i}] (from {r.chunk.source})\n{r.chunk.text}")
    return "\n\n".join(blocks)


def _llm_answer(question: str, results: list[SearchResult]) -> str:
    """Call the Anthropic API. Imported lazily so the app runs without the SDK."""
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    response = client.messages.create(
        model=os.environ.get("RAG_MODEL", "claude-haiku-4-5-20251001"),
        max_tokens=600,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": (
                f"Document excerpts:\n\n{_format_context(results)}\n\n"
                f"Question: {question}"
            ),
        }],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def _extractive_answer(results: list[SearchResult]) -> str:
    lines = ["**Most relevant passages** (no API key set — extractive mode):\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"**[{i}] {r.chunk.source}** (similarity {r.score:.2f})\n> {r.chunk.text}\n")
    return "\n".join(lines)


def answer_question(store: VectorStore, question: str, k: int = 4) -> Answer:
    """Retrieve top-k chunks and generate an answer."""
    results = store.search(question, k=k)
    if not results:
        return Answer(text="No relevant passages found.", sources=[])

    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return Answer(text=_llm_answer(question, results),
                          sources=results, mode="llm")
        except Exception as exc:  # graceful degradation
            fallback = _extractive_answer(results)
            return Answer(
                text=f"⚠️ LLM call failed ({exc}); falling back.\n\n{fallback}",
                sources=results,
            )

    return Answer(text=_extractive_answer(results), sources=results)
