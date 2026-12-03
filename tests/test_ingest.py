"""Tests for src.ingest — chunking and document loading.

Only covers the pure-logic paths (no embedding/FAISS deps required),
so this suite runs with plain ``python -m unittest`` with no extra installs.
"""

from __future__ import annotations

import unittest

from src.ingest import Chunk, chunk_text, load_document


class ChunkIdTests(unittest.TestCase):
    def test_id_combines_source_and_position(self):
        chunk = Chunk(text="hello", source="doc.txt", position=2)
        self.assertEqual(chunk.id, "doc.txt::chunk2")


class ChunkTextTests(unittest.TestCase):
    def test_rejects_overlap_not_smaller_than_chunk_size(self):
        with self.assertRaises(ValueError):
            chunk_text("some text", source="doc.txt", chunk_size=100, overlap=100)

    def test_short_text_produces_single_chunk(self):
        chunks = chunk_text("A short sentence.", source="doc.txt", chunk_size=500, overlap=100)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "A short sentence.")
        self.assertEqual(chunks[0].source, "doc.txt")
        self.assertEqual(chunks[0].position, 0)

    def test_long_text_splits_into_multiple_chunks_with_increasing_position(self):
        text = "This is a sentence. " * 100  # ~2000 chars
        chunks = chunk_text(text, source="doc.txt", chunk_size=500, overlap=100)
        self.assertGreater(len(chunks), 1)
        self.assertEqual([c.position for c in chunks], list(range(len(chunks))))

    def test_empty_text_produces_no_chunks(self):
        self.assertEqual(chunk_text("", source="doc.txt"), [])


class LoadDocumentTests(unittest.TestCase):
    def test_unsupported_extension_raises(self):
        with self.assertRaises(ValueError):
            load_document("notes.docx")


if __name__ == "__main__":
    unittest.main()
