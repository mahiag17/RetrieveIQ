"""Unit tests for RetrieveIQ's page-preserving deterministic text chunker."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ingestion.chunker import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_pages,
)
from app.ingestion.cleaner import clean_document_pages  # noqa: E402
from app.ingestion.pdf_loader import load_pdf  # noqa: E402


class TestTextChunker(unittest.TestCase):
    """Test suite for ``chunk_pages`` and page/metadata invariants."""

    def test_short_text_creates_single_chunk(self) -> None:
        """Verify short page text yields exactly one chunk with full metadata."""
        pages = [
            {
                "doc_id": "paper_alpha",
                "page": 1,
                "text": "Attention mechanisms connect encoder and decoder states.",
            }
        ]
        chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=75)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["doc_id"], "paper_alpha")
        self.assertEqual(chunks[0]["page"], 1)
        self.assertEqual(
            chunks[0]["text"],
            "Attention mechanisms connect encoder and decoder states.",
        )
        self.assertTrue(chunks[0]["chunk_id"])

    def test_long_text_creates_multiple_ordered_chunks_without_loss(self) -> None:
        """Verify long text splits into multiple ordered chunks retaining all sentences."""
        sentences = [
            f"Sentence {idx:02d} explains retrieval grounded citation mapping."
            for idx in range(1, 13)
        ]
        pages = [{"doc_id": "paper_long", "page": 3, "text": " ".join(sentences)}]

        chunks = chunk_pages(pages, chunk_size=180, chunk_overlap=40)

        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c["text"]) <= 180 for c in chunks))
        self.assertTrue(all(c["doc_id"] == "paper_long" for c in chunks))
        self.assertTrue(all(c["page"] == 3 for c in chunks))

        # Every sentence must appear intact in at least one chunk, in monotonic order.
        first_seen_chunk_idx = []
        for sentence in sentences:
            matches = [i for i, c in enumerate(chunks) if sentence in c["text"]]
            self.assertTrue(matches, f"Missing sentence from chunks: {sentence}")
            first_seen_chunk_idx.append(matches[0])
        self.assertEqual(first_seen_chunk_idx, sorted(first_seen_chunk_idx))

    def test_chunk_overlap_shares_trailing_and_leading_content(self) -> None:
        """Verify consecutive chunks on the same page overlap cleanly."""
        text = (
            "Alpha retrieval encodes queries into dense vectors for search. "
            "Beta indexing stores document embeddings inside Qdrant collections. "
            "Gamma ranking verifies page numbers against PostgreSQL metadata. "
            "Delta synthesis produces answers with exact inline citations."
        )
        pages = [{"doc_id": "overlap_doc", "page": 2, "text": text}]

        chunks = chunk_pages(pages, chunk_size=140, chunk_overlap=50)

        self.assertGreaterEqual(len(chunks), 3)
        for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
            # Find the longest suffix/prefix overlap between consecutive chunks.
            max_overlap = min(len(prev_chunk["text"]), len(next_chunk["text"]))
            shared = 0
            for k in range(max_overlap, 0, -1):
                if prev_chunk["text"].endswith(next_chunk["text"][:k]):
                    shared = k
                    break
            self.assertGreater(
                shared,
                0,
                f"Expected overlap between {prev_chunk['text']!r} and {next_chunk['text']!r}",
            )
            self.assertLessEqual(shared, 50)

    def test_two_pages_never_merge_into_one_chunk(self) -> None:
        """Verify strict page boundary isolation even for tiny pages."""
        pages = [
            {"doc_id": "multi_page", "page": 1, "text": "Page one alpha sentence."},
            {"doc_id": "multi_page", "page": 2, "text": "Page two beta sentence."},
        ]
        chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=75)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["page"], 1)
        self.assertIn("alpha", chunks[0]["text"])
        self.assertNotIn("beta", chunks[0]["text"])
        self.assertEqual(chunks[1]["page"], 2)
        self.assertIn("beta", chunks[1]["text"])
        self.assertNotIn("alpha", chunks[1]["text"])

    def test_empty_pages_produce_no_chunks(self) -> None:
        """Verify empty, whitespace-only, and None pages are skipped cleanly."""
        pages = [
            {"doc_id": "sparse_doc", "page": 1, "text": ""},
            {"doc_id": "sparse_doc", "page": 2, "text": "   \n\t\n  "},
            {"doc_id": "sparse_doc", "page": 3, "text": None},
            {"doc_id": "sparse_doc", "page": 4, "text": "Only non-empty page content."},
        ]
        chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=30)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["page"], 4)
        self.assertEqual(chunks[0]["text"], "Only non-empty page content.")

    def test_invalid_chunk_size_raises_value_error(self) -> None:
        """Verify non-positive, boolean, or non-integer chunk_size fails loudly."""
        pages = [{"doc_id": "doc", "page": 1, "text": "Valid text."}]
        for bad_size in (0, -10, True, "500", 500.5):
            with self.subTest(chunk_size=bad_size):
                with self.assertRaises(ValueError):
                    chunk_pages(pages, chunk_size=bad_size, chunk_overlap=0)  # type: ignore[arg-type]

    def test_invalid_chunk_overlap_raises_value_error(self) -> None:
        """Verify negative, >= chunk_size, boolean, or non-integer overlap fails."""
        pages = [{"doc_id": "doc", "page": 1, "text": "Valid text."}]
        for bad_overlap in (-1, 500, 600, False, "75", 10.5):
            with self.subTest(chunk_overlap=bad_overlap):
                with self.assertRaises(ValueError):
                    chunk_pages(pages, chunk_size=500, chunk_overlap=bad_overlap)  # type: ignore[arg-type]

    def test_deterministic_chunk_ids_and_uniqueness_across_docs_and_pages(self) -> None:
        """Verify identical inputs yield identical IDs while doc/page changes alter IDs."""
        shared_text = "Identical paragraph appearing across pages and documents."
        run_a = chunk_pages(
            [
                {"doc_id": "doc_one", "page": 1, "text": shared_text},
                {"doc_id": "doc_one", "page": 2, "text": shared_text},
                {"doc_id": "doc_two", "page": 1, "text": shared_text},
            ],
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        )
        run_b = chunk_pages(
            [
                {"doc_id": "doc_one", "page": 1, "text": shared_text},
                {"doc_id": "doc_one", "page": 2, "text": shared_text},
                {"doc_id": "doc_two", "page": 1, "text": shared_text},
            ],
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        )

        self.assertEqual([c["chunk_id"] for c in run_a], [c["chunk_id"] for c in run_b])
        self.assertEqual(len({c["chunk_id"] for c in run_a}), 3)

    def test_cleaner_integration_and_skip_redundant_cleaning(self) -> None:
        """Verify raw pages are cleaned once and clean=False skips re-cleaning."""
        raw_pages = [
            {
                "doc_id": "clean_test",
                "page": 1,
                "text": "  Dense   retriev-\nal   with\n\n\n\nexcessive spacing.  ",
            }
        ]
        chunks = chunk_pages(raw_pages, chunk_size=500, chunk_overlap=50)
        self.assertEqual(chunks[0]["text"], "Dense retrieval with\n\nexcessive spacing.")

        pre_cleaned = clean_document_pages(raw_pages)
        with patch("app.ingestion.chunker.clean_page_text") as mock_clean:
            skipped_chunks = chunk_pages(pre_cleaned, clean=False)
            mock_clean.assert_not_called()
        self.assertEqual(skipped_chunks[0]["text"], "Dense retrieval with\n\nexcessive spacing.")

    def test_paragraph_splitting_and_real_pdf_sentence_page_mapping(self) -> None:
        """Verify paragraph preference and real ColBERT PDF page-level chunking."""
        colbert_pdf = BACKEND_DIR / "data" / "papers" / "colbert.pdf"
        pages = load_pdf(str(colbert_pdf), "colbert")
        cleaned = clean_document_pages(pages)
        chunks = chunk_pages(cleaned, clean=False)

        self.assertGreater(len(chunks), len(cleaned))
        self.assertTrue(all(c["doc_id"] == "colbert" for c in chunks))
        self.assertTrue(all(1 <= c["page"] <= 10 for c in chunks))
        self.assertTrue(all(0 < len(c["text"]) <= DEFAULT_CHUNK_SIZE for c in chunks))
        self.assertEqual(len({c["chunk_id"] for c in chunks}), len(chunks))

        # Known sentence from page 2 of colbert.pdf must map strictly to page 2.
        page2_matches = [
            c for c in chunks
            if "MaxSim operator" in c["text"]
        ]
        self.assertTrue(page2_matches)
        self.assertTrue(all(c["page"] == 2 for c in page2_matches))


if __name__ == "__main__":
    unittest.main()
