"""Unit tests for grounded prompts, GeminiLLM, and citation validation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from google.genai import errors as genai_errors

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.llm.base import LLMConfigurationError, LLMError  # noqa: E402
from app.llm.citations import validate_and_map_citations  # noqa: E402
from app.llm.gemini import GeminiLLM  # noqa: E402
from app.llm.prompts import (  # noqa: E402
    GROUNDED_QA_SYSTEM_PROMPT,
    build_qa_user_prompt,
    format_numbered_passages,
)
from app.retrieval.dense import RetrievedPassage  # noqa: E402

SAMPLE_PASSAGES: list[RetrievedPassage] = [
    {
        "chunk_id": "att_p0001_c0000_aaa111222333",
        "doc_id": "attention_is_all_you_need",
        "document_title": "Attention Is All You Need",
        "page": 1,
        "text": "The Transformer relies solely on attention mechanisms, dispensing with recurrence and convolutions.",
        "score": 0.93,
    },
    {
        "chunk_id": "bert_p0004_c0001_bbb111222333",
        "doc_id": "bert",
        "document_title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        "page": 4,
        "text": "BERT pre-trains deep bidirectional representations using Masked Language Model and Next Sentence Prediction.",
        "score": 0.85,
    },
]


class TestPromptsAndCitations(unittest.TestCase):
    """Verify prompt construction and strict citation mapping."""

    def test_prompt_formatting_includes_numbers_titles_pages_and_rules(self) -> None:
        """Verify numbered passages and system prompt grounding rules."""
        self.assertIn("ONLY the supplied research-paper passages", GROUNDED_QA_SYSTEM_PROMPT)
        self.assertIn("[1]", GROUNDED_QA_SYSTEM_PROMPT)
        self.assertIn("sufficient information", GROUNDED_QA_SYSTEM_PROMPT.lower())

        formatted = format_numbered_passages(SAMPLE_PASSAGES)
        self.assertIn("[1] Document: Attention Is All You Need | Page: 1", formatted)
        self.assertIn("[2] Document: BERT:", formatted)
        self.assertIn("| Page: 4", formatted)

        prompt = build_qa_user_prompt("What does Transformer dispense with?", SAMPLE_PASSAGES)
        self.assertIn("Question: What does Transformer dispense with?", prompt)
        self.assertIn("dispensing with recurrence", prompt)

    def test_citation_mapping_and_fabricated_citation_filtering(self) -> None:
        """Verify valid citations map accurately and fabricated markers are stripped."""
        raw_answer = (
            "The Transformer removes recurrence [1], unlike BERT [2], "
            "and uses imaginary kernel X [99] or [0, 2]."
        )
        cleaned, citations = validate_and_map_citations(raw_answer, SAMPLE_PASSAGES)

        self.assertNotIn("[99]", cleaned)
        self.assertNotIn("[0]", cleaned)
        self.assertIn("[1]", cleaned)
        self.assertIn("[2]", cleaned)

        self.assertEqual([c["citation_number"] for c in citations], [1, 2])
        self.assertEqual(citations[0]["doc_id"], "attention_is_all_you_need")
        self.assertEqual(citations[0]["page"], 1)
        self.assertEqual(citations[0]["chunk_id"], "att_p0001_c0000_aaa111222333")
        self.assertEqual(citations[1]["doc_id"], "bert")
        self.assertEqual(citations[1]["page"], 4)


class TestGeminiLLM(unittest.TestCase):
    """Verify GeminiLLM SDK integration, configuration, and error handling."""

    def test_missing_api_key_raises_configuration_error(self) -> None:
        """Verify missing GEMINI_API_KEY fails clearly without leaking secrets."""
        with patch.dict("os.environ", {}, clear=True):
            llm = GeminiLLM(api_key="")
            with self.assertRaises(LLMConfigurationError):
                llm.generate_answer("What is attention?", SAMPLE_PASSAGES)

    def test_generate_answer_passes_system_prompt_and_returns_text(self) -> None:
        """Verify GeminiLLM forwards system prompt, model, timeout, and returns text."""
        captured: dict[str, Any] = {}

        class _FakeModels:
            def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
                captured["model"] = model
                captured["contents"] = contents
                captured["config"] = config
                return SimpleNamespace(text="Transformers use self-attention [1].")

        def _fake_factory(api_key: str, timeout_ms: int) -> Any:
            captured["api_key"] = api_key
            captured["timeout_ms"] = timeout_ms
            return SimpleNamespace(models=_FakeModels())

        llm = GeminiLLM(
            api_key="test-key-not-real",
            model_name="gemini-2.5-flash",
            timeout_seconds=15.0,
            client_factory=_fake_factory,
        )
        answer = llm.generate_answer("What does Transformer use?", SAMPLE_PASSAGES)

        self.assertEqual(answer, "Transformers use self-attention [1].")
        self.assertEqual(captured["model"], "gemini-2.5-flash")
        self.assertEqual(captured["timeout_ms"], 15000)
        self.assertIn("[1] Document: Attention Is All You Need | Page: 1", captured["contents"])
        self.assertEqual(captured["config"].system_instruction, GROUNDED_QA_SYSTEM_PROMPT)

    def test_api_error_timeout_and_empty_response_raise_llm_error(self) -> None:
        """Verify SDK APIError, TimeoutError, and blank output raise LLMError."""

        class _TimeoutModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                raise TimeoutError("timed out")

        llm_timeout = GeminiLLM(
            api_key="test-key",
            client_factory=lambda *_: SimpleNamespace(models=_TimeoutModels()),
        )
        with self.assertRaises(LLMError):
            llm_timeout.generate_answer("Question?", SAMPLE_PASSAGES)

        class _ApiErrorModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                raise genai_errors.APIError(503, {"error": {"message": "unavailable"}})

        llm_api_err = GeminiLLM(
            api_key="test-key",
            client_factory=lambda *_: SimpleNamespace(models=_ApiErrorModels()),
        )
        with self.assertRaises(LLMError):
            llm_api_err.generate_answer("Question?", SAMPLE_PASSAGES)

        class _EmptyModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                return SimpleNamespace(text="   ")

        llm_empty = GeminiLLM(
            api_key="test-key",
            client_factory=lambda *_: SimpleNamespace(models=_EmptyModels()),
        )
        with self.assertRaises(LLMError):
            llm_empty.generate_answer("Question?", SAMPLE_PASSAGES)


if __name__ == "__main__":
    unittest.main()
