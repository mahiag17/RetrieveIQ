"""API tests for RetrieveIQ's POST /chat and GET /health endpoints."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.dependencies import get_dense_retriever, get_llm  # noqa: E402
from app.db.session import get_db  # noqa: E402
from app.llm.base import BaseLLM, LLMConfigurationError, LLMError  # noqa: E402
from app.main import create_app  # noqa: E402
from app.retrieval.dense import DenseRetrievalError, RetrievedPassage  # noqa: E402


class _StubRetriever:
    def __init__(
        self,
        passages: list[RetrievedPassage] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.passages = passages or []
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        question: str,
        db_session: Any,
        *,
        top_k: int | None = None,
        doc_id: str | None = None,
    ) -> list[RetrievedPassage]:
        self.calls.append({"question": question, "top_k": top_k, "doc_id": doc_id})
        if self.error is not None:
            raise self.error
        return list(self.passages[: top_k or len(self.passages)])


class _StubLLM(BaseLLM):
    def __init__(self, answer: str = "", *, error: Exception | None = None) -> None:
        self.answer = answer
        self.error = error
        self.calls = 0

    def generate_answer(self, question: str, passages: Any) -> str:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.answer


def _fake_db_dep():
    yield object()


class TestChatAPI(unittest.TestCase):
    """Verify POST /chat validation, grounding, citations, and error handling."""

    def _make_client(self, retriever: Any, llm: Any) -> TestClient:
        app = create_app()
        app.dependency_overrides[get_db] = _fake_db_dep
        app.dependency_overrides[get_dense_retriever] = lambda: retriever
        app.dependency_overrides[get_llm] = lambda: llm
        return TestClient(app)

    def test_health_endpoint_still_ok(self) -> None:
        """Verify Phase 0 GET /health remains intact."""
        client = TestClient(create_app())
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})

    def test_chat_success_returns_grounded_answer_and_verified_citations(self) -> None:
        """Verify POST /chat returns answer, verified citations, and passage count."""
        passages: list[RetrievedPassage] = [
            {
                "chunk_id": "attention_is_all_you_need_p0003_c0000_abcd1234ef56",
                "doc_id": "attention_is_all_you_need",
                "document_title": "Attention Is All You Need",
                "page": 3,
                "text": "The Transformer uses stacked self-attention layers.",
                "score": 0.91,
            },
            {
                "chunk_id": "attention_is_all_you_need_p0001_c0001_1234abcd5678",
                "doc_id": "attention_is_all_you_need",
                "document_title": "Attention Is All You Need",
                "page": 1,
                "text": "Dispensing with recurrence and convolutions entirely.",
                "score": 0.88,
            },
        ]
        retriever = _StubRetriever(passages=passages)
        llm = _StubLLM(
            answer="The Transformer relies solely on attention mechanisms [1], removing recurrence [99]."
        )
        client = self._make_client(retriever, llm)

        resp = client.post(
            "/chat",
            json={"question": "What is the main idea behind the Transformer?", "top_k": 2},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        self.assertEqual(data["question"], "What is the main idea behind the Transformer?")
        self.assertNotIn("[99]", data["answer"])
        self.assertIn("[1]", data["answer"])
        self.assertEqual(data["retrieved_passages"], 2)
        self.assertEqual(
            data["citations"],
            [
                {
                    "citation_number": 1,
                    "doc_id": "attention_is_all_you_need",
                    "document_title": "Attention Is All You Need",
                    "page": 3,
                    "chunk_id": "attention_is_all_you_need_p0003_c0000_abcd1234ef56",
                }
            ],
        )

    def test_chat_with_no_relevant_passages_skips_llm(self) -> None:
        """Verify empty retrieval returns clear insufficient-info response."""
        retriever = _StubRetriever(passages=[])
        llm = _StubLLM(answer="Should not be called")
        client = self._make_client(retriever, llm)

        resp = client.post("/chat", json={"question": "What is GPT-4's parameter count?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["retrieved_passages"], 0)
        self.assertEqual(data["citations"], [])
        self.assertIn("Insufficient information", data["answer"])
        self.assertEqual(llm.calls, 0)

    def test_chat_validation_returns_422(self) -> None:
        """Verify blank question, out-of-range top_k, and bool top_k return HTTP 422."""
        client = self._make_client(_StubRetriever(), _StubLLM())

        for bad_payload in (
            {"question": "   "},
            {"question": ""},
            {"question": "Valid question?", "top_k": 0},
            {"question": "Valid question?", "top_k": 999},
            {"question": "Valid question?", "top_k": True},
        ):
            with self.subTest(payload=bad_payload):
                resp = client.post("/chat", json=bad_payload)
                self.assertEqual(resp.status_code, 422)

    def test_chat_handles_retrieval_and_llm_failures_safely(self) -> None:
        """Verify backend failures map to safe HTTP error codes without exposing internals."""
        client_ret_err = self._make_client(
            _StubRetriever(error=DenseRetrievalError("secret db host failed")),
            _StubLLM(),
        )
        r1 = client_ret_err.post("/chat", json={"question": "What is LoRA?"})
        self.assertEqual(r1.status_code, 503)
        self.assertNotIn("secret db host", r1.json()["detail"])

        passages: list[RetrievedPassage] = [
            {
                "chunk_id": "lora_p0001_c0000_111122223333",
                "doc_id": "lora",
                "document_title": "LoRA: Low-Rank Adaptation of Large Language Models",
                "page": 1,
                "text": "LoRA freezes pre-trained weights.",
                "score": 0.9,
            }
        ]
        client_missing_key = self._make_client(
            _StubRetriever(passages=passages),
            _StubLLM(error=LLMConfigurationError("missing key")),
        )
        r2 = client_missing_key.post("/chat", json={"question": "What is LoRA?"})
        self.assertEqual(r2.status_code, 503)

        client_llm_err = self._make_client(
            _StubRetriever(passages=passages),
            _StubLLM(error=LLMError("upstream failure")),
        )
        r3 = client_llm_err.post("/chat", json={"question": "What is LoRA?"})
        self.assertEqual(r3.status_code, 502)


if __name__ == "__main__":
    unittest.main()
