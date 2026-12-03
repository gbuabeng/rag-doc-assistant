"""Document loading and chunking.

Supports PDF (via pypdf) and plain-text files. Documents are split into
overlapping character windows so that answers spanning a boundary are still
retrievable.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Chunk:
    """A retrievable unit of text with provenance metadata."""

    text: str
    source: str   # file name
    position: int  # chunk index within the source document

    @property
    def id(self) -> str:
        return f"{self.source}::chunk{self.position}"


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


LOADERS = {".pdf": _read_pdf, ".txt": _read_txt, ".md": _read_txt}


SUPPORTED_SUFFIXES = tuple(LOADERS)


def _normalise_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_document(path: str | Path) -> str:
    """Load a single document and return its raw text."""
    path = Path(path)
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return _normalise_whitespace(loader(path))


def load_document_bytes(name: str, data: bytes) -> str:
    """Extract text from an in-memory document (e.g. an upload or a blob)."""
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix in (".txt", ".md"):
        text = data.decode("utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: {suffix or '(none)'}")
    return _normalise_whitespace(text)


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[Chunk]:
    """Split text into overlapping windows, preferring sentence boundaries.

    We slide a window of ``chunk_size`` characters, then extend or trim to the
    nearest sentence end where possible so chunks read naturally.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    start, position = 0, 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)

        # try to end on a sentence boundary within the last 30% of the window
        if end < n:
            window = text[start:end]
            boundary = max(window.rfind(". "), window.rfind("\n"))
            if boundary > chunk_size * 0.7:
                end = start + boundary + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(text=piece, source=source, position=position))
            position += 1

        if end >= n:
            break
        start = end - overlap

    return chunks


def load_corpus(
    folder: str | Path,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[Chunk]:
    """Load and chunk every supported document in a folder."""
    folder = Path(folder)
    chunks: list[Chunk] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in LOADERS:
            text = load_document(path)
            chunks.extend(chunk_text(text, source=path.name,
                                     chunk_size=chunk_size, overlap=overlap))
    return chunks
