"""Retrieval-augmented answer generation.

``LLM_PROVIDER`` selects how answers are written:

- ``anthropic``: Claude via the Anthropic API (needs ``ANTHROPIC_API_KEY``)
- ``azure_openai``: a chat deployment on Azure OpenAI
- ``extractive``: no LLM; returns the best passages (fully offline)

If ``LLM_PROVIDER`` is unset, Anthropic is used when ``ANTHROPIC_API_KEY`` is
present and extractive mode otherwise, which keeps the original behaviour.
Any LLM failure degrades to extractive mode instead of failing the request.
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

MAX_TOKENS = 600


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


def _user_message(question: str, results: list[SearchResult]) -> str:
    return f"Document excerpts:\n\n{_format_context(results)}\n\nQuestion: {question}"


def _anthropic_answer(question: str, results: list[SearchResult]) -> str:
    import anthropic  # lazy import so the SDK is optional

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    response = client.messages.create(
        model=os.environ.get("RAG_MODEL", "claude-haiku-4-5-20251001"),
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _user_message(question, results)}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def _azure_openai_answer(question: str, results: list[SearchResult]) -> str:
    from openai import AzureOpenAI

    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    if api_key:
        client = AzureOpenAI(azure_endpoint=endpoint, api_key=api_key,
                             api_version=api_version)
    else:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider

        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")
        client = AzureOpenAI(azure_endpoint=endpoint, azure_ad_token_provider=token_provider,
                             api_version=api_version)

    response = client.chat.completions.create(
        model=os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o-mini"),
        max_tokens=MAX_TOKENS,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_message(question, results)},
        ],
    )
    return response.choices[0].message.content or ""


def _extractive_answer(results: list[SearchResult]) -> str:
    lines = ["**Most relevant passages** (extractive mode — no LLM configured):\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"**[{i}] {r.chunk.source}** (similarity {r.score:.2f})\n> {r.chunk.text}\n")
    return "\n".join(lines)


def llm_provider() -> str:
    provider = os.environ.get("LLM_PROVIDER", "").lower()
    if provider:
        return provider
    return "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "extractive"


_GENERATORS = {
    "anthropic": _anthropic_answer,
    "azure_openai": _azure_openai_answer,
}


def answer_question(store: VectorStore, question: str, k: int = 4) -> Answer:
    """Retrieve top-k chunks and generate an answer."""
    results = store.search(question, k=k)
    if not results:
        return Answer(text="No relevant passages found.", sources=[])

    provider = llm_provider()
    generate = _GENERATORS.get(provider)
    if generate is None:
        return Answer(text=_extractive_answer(results), sources=results)

    try:
        return Answer(text=generate(question, results), sources=results, mode=provider)
    except Exception as exc:  # graceful degradation
        fallback = _extractive_answer(results)
        return Answer(
            text=f"⚠️ LLM call failed ({type(exc).__name__}); falling back.\n\n{fallback}",
            sources=results,
        )
