"""API tests for RetrieveIQ's POST /chat and GET /health endpoints (with Stage 10.5 auth & isolation)."""

from __future__ import annotations

import secrets
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.dependencies import get_dense_retriever, get_llm  # noqa: E402
from app.auth import create_access_token, hash_password  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import Document, DocumentChunk, User  # noqa: E402
from app.db.session import create_db_engine, get_db  # noqa: E402
from app.llm.base import BaseLLM, LLMConfigurationError, LLMError  # noqa: E402
from app.main import create_app  # noqa: E402
from app.retrieval.dense import DenseRetrievalError, DenseRetriever, RetrievedPassage  # noqa: E402
from app.retrieval.vector_store import QdrantVectorStore  # noqa: E402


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
        user_id: Any = None,
        top_k: int | None = None,
        doc_id: str | None = None,
    ) -> list[RetrievedPassage]:
        self.calls.append({"question": question, "top_k": top_k, "doc_id": doc_id, "user_id": user_id})
        if self.error is not None:
            raise self.error
        filtered = [p for p in self.passages if doc_id is None or p["doc_id"] == doc_id]
        return list(filtered[: top_k or len(filtered)])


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


class _FixedEmbedder:
    def embed_query(self, _query: str) -> np.ndarray:
        vec = np.zeros((384,), dtype=np.float32)
        vec[0] = 1.0
        return vec


class _InMemoryTenantQdrantClient:
    """Minimal Qdrant mock evaluating tenant and doc_id filters cleanly."""

    def __init__(self, points: list[dict[str, Any]]) -> None:
        self._points = points

    def query_points(self, *, query_filter=None, limit=5, **_kwargs: Any) -> Any:
        from types import SimpleNamespace
        from app.retrieval.tenant import matches_qdrant_filter

        hits = []
        for idx, pt in enumerate(self._points):
            if matches_qdrant_filter(pt["payload"], query_filter):
                hits.append(
                    SimpleNamespace(
                        id=str(idx),
                        score=float(pt.get("score", 0.9)),
                        payload=dict(pt["payload"]),
                    )
                )
        hits.sort(key=lambda item: item.score, reverse=True)
        return SimpleNamespace(points=hits[:limit])


class TestChatAPI(unittest.TestCase):
    """Verify POST /chat authentication, tenant retrieval, grounding, citations, and errors."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "chat_api.db"
        self.engine = create_db_engine(f"sqlite:///{self.db_path}")

        @event.listens_for(self.engine, "connect")
        def _fk_on(dbapi_connection, _record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self.SessionFactory = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )
        self.settings = Settings(
            _env_file=None,
            app_env="test",
            jwt_secret_key=secrets.token_urlsafe(48),
        )
        with self.SessionFactory() as db:
            self.user_a = User(
                email="chat-alice@retrieveiq.local",
                password_hash=hash_password("AlicePass123!"),
                is_active=True,
                role="user",
                token_version=0,
            )
            self.user_b = User(
                email="chat-bob@retrieveiq.local",
                password_hash=hash_password("BobPass123!"),
                is_active=True,
                role="user",
                token_version=0,
            )
            db.add_all([self.user_a, self.user_b])
            db.commit()
            db.refresh(self.user_a)
            db.refresh(self.user_b)

        token_a, _ = create_access_token(user_id=self.user_a.id, token_version=0, settings=self.settings)
        token_b, _ = create_access_token(user_id=self.user_b.id, token_version=0, settings=self.settings)
        self.headers_a = {"Authorization": f"Bearer {token_a}"}
        self.headers_b = {"Authorization": f"Bearer {token_b}"}

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _make_client(self, retriever: Any, llm: Any, *, auth_headers: dict[str, str] | None = None) -> TestClient:
        app = create_app()

        def _override_db():
            db = self.SessionFactory()
            try:
                yield db
            except Exception:
                db.rollback()
                raise
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_settings] = lambda: self.settings
        app.dependency_overrides[get_dense_retriever] = lambda: retriever
        app.dependency_overrides[get_llm] = lambda: llm
        return TestClient(app, headers=self.headers_a if auth_headers is None else auth_headers)

    def test_health_endpoint_still_ok(self) -> None:
        """Verify Phase 0 GET /health remains intact and unauthenticated."""
        client = TestClient(create_app())
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})

    def test_chat_requires_authentication_and_skips_retriever_and_llm(self) -> None:
        retriever = _StubRetriever(passages=[])
        llm = _StubLLM(answer="Should never run")
        unauth_client = self._make_client(retriever, llm, auth_headers={})

        resp = unauth_client.post("/chat", json={"question": "What is Attention?"})
        self.assertEqual(resp.status_code, 401)
        self.assertEqual(retriever.calls, [])
        self.assertEqual(llm.calls, 0)

    def test_chat_success_returns_grounded_answer_and_verified_citations(self) -> None:
        """Verify POST /chat passes authenticated user_id and returns grounded citations."""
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

        self.assertEqual(retriever.calls[0]["user_id"], self.user_a.id)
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

    def test_chat_isolates_private_documents_shared_benchmarks_and_foreign_doc_id(self) -> None:
        with self.SessionFactory() as db:
            doc_a = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_priv_doc",
                title="Alice Private Research",
                filename="alice.pdf",
                file_path=f"backend/data/uploads/{self.user_a.id}/alice_priv_doc.pdf",
                page_count=1,
                status="completed",
            )
            doc_b = Document(
                user_id=self.user_b.id,
                is_shared=False,
                doc_id="bob_priv_doc",
                title="Bob Secret Research",
                filename="bob.pdf",
                file_path=f"backend/data/uploads/{self.user_b.id}/bob_priv_doc.pdf",
                page_count=1,
                status="completed",
            )
            doc_shared = Document(
                user_id=None,
                is_shared=True,
                doc_id="rag_bench",
                title="RAG Benchmark Paper",
                filename="rag.pdf",
                file_path="backend/data/papers/rag.pdf",
                page_count=10,
                status="completed",
            )
            db.add_all([doc_a, doc_b, doc_shared])
            db.flush()
            db.add_all(
                [
                    DocumentChunk(
                        chunk_id="alice_priv_doc_p0001_c0000_1111aaaa1111",
                        document_id=doc_a.id,
                        doc_id="alice_priv_doc",
                        page=1,
                        text="Alice private neural finding.",
                    ),
                    DocumentChunk(
                        chunk_id="bob_priv_doc_p0001_c0000_2222bbbb2222",
                        document_id=doc_b.id,
                        doc_id="bob_priv_doc",
                        page=1,
                        text="Bob top secret unreleased formula.",
                    ),
                    DocumentChunk(
                        chunk_id="rag_bench_p0002_c0000_3333cccc3333",
                        document_id=doc_shared.id,
                        doc_id="rag_bench",
                        page=2,
                        text="RAG uses dense retrieval over Wikipedia.",
                    ),
                ]
            )
            db.commit()

        qdrant_points = [
            {
                "score": 0.99,
                "payload": {
                    "chunk_id": "bob_priv_doc_p0001_c0000_2222bbbb2222",
                    "doc_id": "bob_priv_doc",
                    "page": 1,
                    "user_id": str(self.user_b.id),
                    "is_shared": False,
                },
            },
            {
                "score": 0.95,
                "payload": {
                    "chunk_id": "alice_priv_doc_p0001_c0000_1111aaaa1111",
                    "doc_id": "alice_priv_doc",
                    "page": 1,
                    "user_id": str(self.user_a.id),
                    "is_shared": False,
                },
            },
            {
                "score": 0.85,
                "payload": {
                    "chunk_id": "rag_bench_p0002_c0000_3333cccc3333",
                    "doc_id": "rag_bench",
                    "page": 2,
                    "user_id": None,
                    "is_shared": True,
                },
            },
        ]
        store = QdrantVectorStore(
            vector_size=384,
            client=_InMemoryTenantQdrantClient(qdrant_points),
        )
        retriever = DenseRetriever(embedder=_FixedEmbedder(), vector_store=store)  # type: ignore[arg-type]
        llm = _StubLLM(answer="Supported finding [1].")
        client = self._make_client(retriever, llm, auth_headers={})

        # User A retrieves own private doc (with doc_id) AND shared benchmark (with doc_id), never Bob's.
        priv_resp = client.post(
            "/chat",
            headers=self.headers_a,
            json={"question": "Private finding?", "doc_id": "alice_priv_doc"},
        )
        self.assertEqual(priv_resp.status_code, 200)
        self.assertEqual(priv_resp.json()["citations"][0]["doc_id"], "alice_priv_doc")

        shared_resp = client.post(
            "/chat",
            headers=self.headers_a,
            json={"question": "What is RAG?", "doc_id": "rag_bench"},
        )
        self.assertEqual(shared_resp.status_code, 200)
        self.assertEqual(shared_resp.json()["citations"][0]["doc_id"], "rag_bench")

        # Unfiltered query for Alice returns only Alice + Shared, never Bob (even though Bob scored 0.99).
        all_a = client.post("/chat", headers=self.headers_a, json={"question": "All papers?", "top_k": 5})
        self.assertEqual(all_a.status_code, 200)
        self.assertEqual(all_a.json()["retrieved_passages"], 2)
        self.assertEqual(all_a.json()["citations"][0]["doc_id"], "alice_priv_doc")

        # Forged foreign doc_id=bob_priv_doc by Alice yields 0 passages and never invokes LLM!
        calls_before = llm.calls
        foreign_resp = client.post(
            "/chat",
            headers=self.headers_a,
            json={"question": "Bob secret formula?", "doc_id": "bob_priv_doc"},
        )
        self.assertEqual(foreign_resp.status_code, 200)
        self.assertEqual(foreign_resp.json()["retrieved_passages"], 0)
        self.assertEqual(foreign_resp.json()["citations"], [])
        self.assertIn("Insufficient information", foreign_resp.json()["answer"])
        self.assertEqual(llm.calls, calls_before)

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
