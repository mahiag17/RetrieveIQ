"""Unit tests for RetrieveIQ's conservative PDF text cleaner."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ingestion.cleaner import (  # noqa: E402
    clean_document_pages,
    clean_page_text,
    detect_repeated_headers_footers,
)


class TestTextCleaner(unittest.TestCase):
    """Test suite for ``clean_page_text`` and document header/footer removal."""

    def test_whitespace_normalization(self) -> None:
        """Verify leading/trailing whitespace and repeated horizontal spaces collapse."""
        raw = "   Dense\t\tpassage    retrieval   \n  uses   dual   encoders.   "
        expected = "Dense passage retrieval\nuses dual encoders."
        self.assertEqual(clean_page_text(raw), expected)

    def test_excessive_blank_line_removal(self) -> None:
        """Verify 3+ consecutive newlines collapse to a single blank line."""
        raw = "Paragraph one.\n\n\n\n\nParagraph two.\n\n\nParagraph three."
        expected = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        self.assertEqual(clean_page_text(raw), expected)

    def test_broken_hyphenation_across_lines(self) -> None:
        """Verify line-break hyphenated words join while subtraction stays intact."""
        raw = (
            "Dense retriev-\nal enables semantic search.\n"
            "Multi-head atten-\n  tion preserves F(x) -\n x residuals."
        )
        expected = (
            "Dense retrieval enables semantic search.\n"
            "Multi-head attention preserves F(x) -\nx residuals."
        )
        self.assertEqual(clean_page_text(raw), expected)

    def test_preserves_punctuation_and_math_symbols(self) -> None:
        """Verify equations, Greek letters, operators, and numbers are preserved."""
        raw = (
            "Attention(Q, K, V) = softmax(Q·K^T / √d_k)V, where d_k = 64, "
            "β1 = 0.9, β2 = 0.98, ϵ = 10−9, and ∑_{i=1}^n α_i ≥ 0.0."
        )
        self.assertEqual(clean_page_text(raw), raw)

    def test_preserves_technical_terminology(self) -> None:
        """Verify tokens, model names, and domain terms remain unchanged."""
        raw = (
            "[CLS] BERT_BASE (L=12, H=768, A=12) + RoBERTa + ColBERT MaxSim "
            "with MRR@10 = 36.7 and FAISS IVFPQ (s=16, P=2000)."
        )
        self.assertEqual(clean_page_text(raw), raw)

    def test_empty_and_none_inputs(self) -> None:
        """Verify None, empty, and whitespace-only strings return '' safely."""
        self.assertEqual(clean_page_text(None), "")
        self.assertEqual(clean_page_text(""), "")
        self.assertEqual(clean_page_text("   \n\t\r\n  "), "")

    def test_repeated_header_footer_detection_across_pages(self) -> None:
        """Verify repeated running headers/footers and page numbers are stripped."""
        pages = [
            {
                "doc_id": "paper_1",
                "page": 1,
                "text": "Proceedings of Neural IR 2025\n1. Introduction\nFirst page body.\n1",
            },
            {
                "doc_id": "paper_1",
                "page": 2,
                "text": "Proceedings of Neural IR 2025\n2. Method\nSecond page body.\n2",
            },
            {
                "doc_id": "paper_1",
                "page": 3,
                "text": "Proceedings of Neural IR 2025\n3. Experiments\nThird page body.\n3",
            },
            {
                "doc_id": "paper_1",
                "page": 4,
                "text": "Proceedings of Neural IR 2025\n4. Conclusion\nFourth page body.\n4",
            },
        ]

        headers, footers = detect_repeated_headers_footers(pages)
        self.assertIn("proceedings of neural ir #", headers)
        self.assertIn("__PAGE_NUMBER__", footers)

        cleaned = clean_document_pages(pages)
        self.assertEqual([p["page"] for p in cleaned], [1, 2, 3, 4])
        self.assertEqual(cleaned[0]["text"], "1. Introduction\nFirst page body.")
        self.assertEqual(cleaned[1]["text"], "2. Method\nSecond page body.")
        self.assertEqual(cleaned[2]["text"], "3. Experiments\nThird page body.")
        self.assertEqual(cleaned[3]["text"], "4. Conclusion\nFourth page body.")

    def test_meaningful_headings_and_short_docs_are_preserved(self) -> None:
        """Verify first/last lines and section headings are not blindly removed."""
        two_page_doc = [
            {"doc_id": "short_doc", "page": 1, "text": "Abstract\nUnique text one.\nCopyright 2025"},
            {"doc_id": "short_doc", "page": 2, "text": "1. Introduction\nUnique text two.\nCopyright 2025"},
        ]
        # Fewer than min_pages=3: nothing should be stripped even if footer repeats.
        cleaned_short = clean_document_pages(two_page_doc)
        self.assertEqual(cleaned_short[0]["text"], two_page_doc[0]["text"])
        self.assertEqual(cleaned_short[1]["text"], two_page_doc[1]["text"])

        four_page_doc = [
            {"doc_id": "doc_a", "page": 1, "text": "Abstract\nOverview of method.\nEnd of page one."},
            {"doc_id": "doc_a", "page": 2, "text": "1. Introduction\nMotivation details.\nEnd of page two."},
            {"doc_id": "doc_a", "page": 3, "text": "2. Architecture\nModel equations.\nEnd of page three."},
            {"doc_id": "doc_a", "page": 4, "text": "3. Conclusion\nFinal remarks.\nEnd of page four."},
        ]
        cleaned_four = clean_document_pages(four_page_doc)
        for original, result in zip(four_page_doc, cleaned_four):
            self.assertEqual(result["text"], original["text"])

    def test_clean_document_pages_rejects_mixed_doc_ids(self) -> None:
        """Verify clean_document_pages rejects pages from multiple documents."""
        mixed = [
            {"doc_id": "doc_1", "page": 1, "text": "Page one"},
            {"doc_id": "doc_2", "page": 1, "text": "Page two"},
        ]
        with self.assertRaises(ValueError):
            clean_document_pages(mixed)


if __name__ == "__main__":
    unittest.main()
