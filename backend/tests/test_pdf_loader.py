"""Unit tests for RetrieveIQ's page-by-page PyMuPDF loader."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ingestion.pdf_loader import PDFLoadError, load_pdf  # noqa: E402


class TestPDFLoader(unittest.TestCase):
    """Test suite for ``load_pdf`` page extraction and error handling."""

    def test_load_synthetic_pdf_preserves_pages_and_boundaries(self) -> None:
        """Verify 1-based page numbers, doc_id, and isolated page text."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "sample.pdf"
            doc = pymupdf.open()
            expected_pages = [
                "First page unique marker alpha",
                "Second page unique marker beta",
                "Third page unique marker gamma",
            ]
            for content in expected_pages:
                page = doc.new_page()
                page.insert_text((72, 72), content)
            doc.save(str(pdf_path))
            doc.close()

            pages = load_pdf(str(pdf_path), "synthetic_doc")

        self.assertEqual(len(pages), 3)
        self.assertEqual([entry["page"] for entry in pages], [1, 2, 3])
        self.assertTrue(all(entry["doc_id"] == "synthetic_doc" for entry in pages))
        self.assertIn("alpha", pages[0]["text"])
        self.assertNotIn("beta", pages[0]["text"])
        self.assertIn("beta", pages[1]["text"])
        self.assertNotIn("alpha", pages[1]["text"])
        self.assertIn("gamma", pages[2]["text"])
        self.assertNotIn("beta", pages[2]["text"])

    def test_load_existing_research_pdf(self) -> None:
        """Verify extraction on an actual corpus research paper PDF."""
        colbert_pdf = BACKEND_DIR / "data" / "papers" / "colbert.pdf"
        self.assertTrue(colbert_pdf.exists(), f"Expected sample PDF at {colbert_pdf}")

        pages = load_pdf(str(colbert_pdf), "colbert")

        self.assertEqual(len(pages), 10)
        self.assertEqual([entry["page"] for entry in pages], list(range(1, 11)))
        self.assertTrue(all(entry["doc_id"] == "colbert" for entry in pages))
        self.assertIn("ColBERT", pages[0]["text"])
        self.assertIn("Late Interaction", pages[0]["text"])
        self.assertNotIn("Document Encoders", pages[0]["text"])
        self.assertIn("Document Encoders", pages[3]["text"])
        self.assertIn("3.3\nLate Interaction", pages[3]["text"])

    def test_invalid_path_raises_file_not_found(self) -> None:
        """Verify missing PDF paths raise FileNotFoundError."""
        missing_path = BACKEND_DIR / "data" / "papers" / "does_not_exist.pdf"
        with self.assertRaises(FileNotFoundError):
            load_pdf(str(missing_path), "missing_doc")

    def test_directory_path_raises_pdf_load_error(self) -> None:
        """Verify passing a directory instead of a file raises PDFLoadError."""
        with self.assertRaises(PDFLoadError):
            load_pdf(str(BACKEND_DIR / "data" / "papers"), "dir_doc")

    def test_empty_doc_id_or_path_raises_value_error(self) -> None:
        """Verify empty doc_id or pdf_path raises ValueError."""
        with self.assertRaises(ValueError):
            load_pdf("some.pdf", "   ")
        with self.assertRaises(ValueError):
            load_pdf("   ", "valid_doc")

    def test_zero_byte_pdf_raises_pdf_load_error(self) -> None:
        """Verify zero-byte PDFs raise PDFLoadError."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            empty_file = Path(tmp_dir) / "empty.pdf"
            empty_file.write_bytes(b"")
            with self.assertRaises(PDFLoadError):
                load_pdf(str(empty_file), "empty_doc")

    def test_corrupt_unreadable_pdf_raises_pdf_load_error(self) -> None:
        """Verify corrupt/non-PDF files raise PDFLoadError."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            corrupt_file = Path(tmp_dir) / "corrupt.pdf"
            corrupt_file.write_bytes(b"not a valid pdf payload")
            with self.assertRaises(PDFLoadError):
                load_pdf(str(corrupt_file), "corrupt_doc")

    def test_blank_text_only_pdf_raises_pdf_load_error(self) -> None:
        """Verify a PDF whose pages have no extractable text raises PDFLoadError."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            blank_pdf = Path(tmp_dir) / "blank.pdf"
            doc = pymupdf.open()
            doc.new_page()
            doc.save(str(blank_pdf))
            doc.close()
            with self.assertRaises(PDFLoadError):
                load_pdf(str(blank_pdf), "blank_doc")


if __name__ == "__main__":
    unittest.main()
