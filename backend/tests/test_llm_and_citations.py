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
            sleep_fn=lambda _s: None,
        )
        with self.assertRaises(LLMError):
            llm_timeout.generate_answer("Question?", SAMPLE_PASSAGES)

        class _ApiErrorModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                raise genai_errors.APIError(503, {"error": {"message": "unavailable"}})

        llm_api_err = GeminiLLM(
            api_key="test-key",
            client_factory=lambda *_: SimpleNamespace(models=_ApiErrorModels()),
            sleep_fn=lambda _s: None,
        )
        with self.assertRaises(LLMError):
            llm_api_err.generate_answer("Question?", SAMPLE_PASSAGES)

        class _EmptyModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                return SimpleNamespace(text="   ")

        llm_empty = GeminiLLM(
            api_key="test-key",
            client_factory=lambda *_: SimpleNamespace(models=_EmptyModels()),
            sleep_fn=lambda _s: None,
        )
        with self.assertRaises(LLMError):
            llm_empty.generate_answer("Question?", SAMPLE_PASSAGES)

    def test_retries_transient_http_and_timeout_errors_and_recovers(self) -> None:
        """Verify 429, 502, 503, 504, and TimeoutError retry up to 3 attempts and recover."""
        transient_cases = [
            ("429", genai_errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED"}})),
            ("502", genai_errors.APIError(502, {"error": {"message": "bad gateway"}})),
            ("503", genai_errors.APIError(503, {"error": {"message": "unavailable"}})),
            ("504", genai_errors.APIError(504, {"error": {"message": "gateway timeout"}})),
            ("timeout", TimeoutError("request timed out")),
        ]
        for label, exc_to_raise in transient_cases:
            with self.subTest(case=label):
                calls = {"n": 0}
                sleeps: list[float] = []

                class _FlakyModels:
                    def generate_content(self, **_kwargs: Any) -> Any:
                        calls["n"] += 1
                        if calls["n"] < 3:
                            raise exc_to_raise
                        return SimpleNamespace(text="Recovered answer [1].")

                llm = GeminiLLM(
                    api_key="AIzaFakeKey1234567890",
                    backoff_base_seconds=1.0,
                    max_backoff_seconds=8.0,
                    client_factory=lambda *_: SimpleNamespace(models=_FlakyModels()),
                    sleep_fn=sleeps.append,
                    jitter_fn=lambda _a, b: b * 0.5,
                )
                result = llm.generate_answer("What is attention?", SAMPLE_PASSAGES)
                self.assertEqual(result, "Recovered answer [1].")
                self.assertEqual(calls["n"], 3)
                self.assertEqual(len(sleeps), 2)
                self.assertGreater(sleeps[1], sleeps[0])

    def test_retry_cap_and_permanent_errors_not_retried(self) -> None:
        """Verify max_attempts=3 limit and that 400/403/config errors never retry."""
        # Exhausting 3 attempts on persistent 503 stops at 3 calls.
        attempts = {"n": 0}

        class _Always503Models:
            def generate_content(self, **_kwargs: Any) -> Any:
                attempts["n"] += 1
                raise genai_errors.APIError(503, {"error": {"message": "busy"}})

        llm_503 = GeminiLLM(
            api_key="test-key",
            client_factory=lambda *_: SimpleNamespace(models=_Always503Models()),
            sleep_fn=lambda _s: None,
        )
        with self.assertRaises(LLMError):
            llm_503.generate_answer("Question?", SAMPLE_PASSAGES)
        self.assertEqual(attempts["n"], 3)

        # Permanent 400 and 403 fail on attempt 1 without sleeping or retrying.
        for code in (400, 403):
            perm_calls = {"n": 0}
            sleeps: list[float] = []

            class _PermModels:
                def generate_content(self, _code=code, **_kwargs: Any) -> Any:
                    perm_calls["n"] += 1
                    raise genai_errors.APIError(_code, {"error": {"message": "bad request"}})

            llm_perm = GeminiLLM(
                api_key="test-key",
                client_factory=lambda *_, cls=_PermModels: SimpleNamespace(models=cls()),
                sleep_fn=sleeps.append,
            )
            with self.assertRaises(LLMError):
                llm_perm.generate_answer("Question?", SAMPLE_PASSAGES)
            self.assertEqual(perm_calls["n"], 1)
            self.assertEqual(sleeps, [])

        # Missing API key never calls client or sleeps.
        sleeps_cfg: list[float] = []
        with patch.dict("os.environ", {}, clear=True):
            llm_cfg = GeminiLLM(api_key="", sleep_fn=sleeps_cfg.append)
            with self.assertRaises(LLMConfigurationError):
                llm_cfg.generate_answer("Question?", SAMPLE_PASSAGES)
        self.assertEqual(sleeps_cfg, [])

    def test_retry_stops_if_turn_time_budget_exceeded(self) -> None:
        """Verify retry backoff does not exceed max_retry_duration_seconds."""
        calls = {"n": 0}
        now = {"t": 0.0}

        class _Slow503Models:
            def generate_content(self, **_kwargs: Any) -> Any:
                calls["n"] += 1
                now["t"] += 26.0
                raise genai_errors.APIError(503, {"error": {"message": "busy"}})

        llm = GeminiLLM(
            api_key="test-key",
            max_attempts=3,
            backoff_base_seconds=1.0,
            max_retry_duration_seconds=25.0,
            client_factory=lambda *_: SimpleNamespace(models=_Slow503Models()),
            sleep_fn=lambda _s: None,
            clock_fn=lambda: now["t"],
        )
        with self.assertRaises(LLMError):
            llm.generate_answer("Question?", SAMPLE_PASSAGES)
        self.assertEqual(calls["n"], 1)


if __name__ == "__main__":
    unittest.main()
