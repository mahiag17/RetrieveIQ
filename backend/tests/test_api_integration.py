"""Stage 7 cross-router integration and regression tests for RetrieveIQ Phase 8 APIs."""

from __future__ import annotations

import secrets
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import event, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.grader import BaseEvidenceGrader, EvidenceGradingResult  # noqa: E402
from app.agent.rewriter import BaseQueryRewriter  # noqa: E402
from app.api.dependencies import (  # noqa: E402
    get_citation_verifier,
    get_db_session_factory,
    get_dense_retriever,
    get_embedder,
    get_evidence_grader,
    get_llm,
    get_query_rewriter,
    get_retrieval_dispatcher,
    get_vector_store,
)
from app.auth import create_access_token, hash_password  # noqa: E402
from app.citations.verifier import CitationVerifier  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import Document, DocumentChunk, EvaluationRun, User  # noqa: E402
from app.db.session import create_db_engine, get_db  # noqa: E402
from app.llm.base import BaseLLM  # noqa: E402
from app.main import create_app  # noqa: E402
from app.retrieval.dense import RetrievedPassage  # noqa: E402
from app.retrieval.dispatcher import RetrievalDispatcher  # noqa: E402
from app.retrieval.tenant import document_access_filter  # noqa: E402


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        return doc.tobytes()
    finally:
        doc.close()


class _DeterministicEmbedder:
    embedding_dimension = 384
    batch_size = 32

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 384), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return np.ones(384, dtype=np.float32)


class _InMemoryVectorStore:
    def __init__(self) -> None:
        self.points_by_doc: dict[str, list[dict]] = {}

    def ensure_collection(self) -> None:
        return None

    def upsert_chunks(self, chunks, embeddings, *, batch_size: int = 64) -> int:
        for chunk in chunks:
            self.points_by_doc.setdefault(chunk["doc_id"], []).append(chunk)
        return len(chunks)

    def delete_by_doc_id(self, doc_id: str) -> None:
        self.points_by_doc.pop(doc_id, None)


class _DBBackedDispatcher(RetrievalDispatcher):
    """Lightweight retrieval stub serving persisted chunks from the test database."""

    def retrieve(
        self,
        *,
        method: str = "hybrid_rerank",
        question: str,
        db_session: Session,
        user_id: Any = None,
        top_k: int = 5,
        candidate_k: int = 20,
        doc_id: str | None = None,
    ) -> list[RetrievedPassage]:
        stmt = (
            select(DocumentChunk)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(document_access_filter(user_id))
        )
        if doc_id is not None:
            stmt = stmt.where(DocumentChunk.doc_id == doc_id)
        chunks = db_session.execute(stmt.limit(top_k)).scalars().all()
        return [
            {
                "chunk_id": ch.chunk_id,
                "doc_id": ch.doc_id,
                "document_title": ch.document.title if ch.document else ch.doc_id,
                "page": ch.page,
                "text": ch.text,
                "score": 0.95,
            }
            for ch in chunks
        ]


class _DBBackedDenseRetriever:
    def retrieve(
        self,
        question: str,
        db: Session,
        *,
        user_id: Any = None,
        top_k: int = 5,
        doc_id: str | None = None,
    ) -> list[RetrievedPassage]:
        stmt = (
            select(DocumentChunk)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(document_access_filter(user_id))
        )
        if doc_id is not None:
            stmt = stmt.where(DocumentChunk.doc_id == doc_id)
        chunks = db.execute(stmt.limit(top_k)).scalars().all()
        return [
            {
                "chunk_id": ch.chunk_id,
                "doc_id": ch.doc_id,
                "document_title": ch.document.title if ch.document else ch.doc_id,
                "page": ch.page,
                "text": ch.text,
                "score": 0.9,
            }
            for ch in chunks
        ]


class _AlwaysSufficientGrader(BaseEvidenceGrader):
    def grade(self, question: str, passages) -> EvidenceGradingResult:
        return EvidenceGradingResult(
            grade="sufficient",
            reason="Uploaded paper contains relevant answer text.",
            relevant_chunk_ids=[p["chunk_id"] for p in passages],
        )


class _NoOpRewriter(BaseQueryRewriter):
    def rewrite(self, original_question: str, current_query: str, query_history, grade_reason: str) -> str:
        return current_query + " refined"


class _GroundedStubLLM(BaseLLM):
    def generate_answer(self, question: str, passages) -> str:
        return "Hybrid retrieval fuses BM25 and dense rankings using RRF [1]."


class TestPhase8EndToEndIntegration(unittest.TestCase):
    """Cross-router integration, OpenAPI completeness, and DB 503 consistency checks."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.upload_dir = self.tmp_path / "uploads"
        self.db_path = self.tmp_path / "integration.db"
        self.engine = create_db_engine(f"sqlite:///{self.db_path}")

        @event.listens_for(self.engine, "connect")
        def _enable_sqlite_fks(dbapi_connection, _record) -> None:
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

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def test_cross_router_flow_health_documents_conversations_chat_and_evaluations(self) -> None:
        run_id = uuid.uuid4()
        user_id = uuid.uuid4()
        with self.SessionFactory() as db:
            db.add(
                User(
                    id=user_id,
                    email="integration-user@retrieveiq.local",
                    password_hash=hash_password("StrongPass123!"),
                    is_active=True,
                    role="user",
                    token_version=0,
                )
            )
            db.add(
                EvaluationRun(
                    id=run_id,
                    run_name="integration_p7",
                    status="completed",
                    created_at=datetime(2026, 12, 26, 0, 0, tzinfo=timezone.utc),
                    metrics={
                        "schema_version": "1.0.0",
                        "phase": "phase7_agent_vs_baseline",
                        "pipelines": {
                            "agent": {
                                "pipeline": "agent",
                                "completed_questions": 1,
                                "per_question": [
                                    {"question_id": "q_001", "is_answerable": True, "status": "ok"}
                                ],
                            }
                        },
                        "paired_comparison": {"common_ok_question_count": 1},
                    },
                )
            )
            db.commit()

        store = _InMemoryVectorStore()
        settings = Settings(
            _env_file=None,
            app_env="test",
            jwt_secret_key=secrets.token_urlsafe(48),
            upload_dir=str(self.upload_dir),
            max_upload_size_bytes=5 * 1024 * 1024,
        )
        token, _ = create_access_token(
            user_id=user_id,
            token_version=0,
            settings=settings,
        )
        auth_headers = {"Authorization": f"Bearer {token}"}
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
        app.dependency_overrides[get_db_session_factory] = lambda: self.SessionFactory
        app.dependency_overrides[get_embedder] = lambda: _DeterministicEmbedder()
        app.dependency_overrides[get_vector_store] = lambda: store
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_retrieval_dispatcher] = lambda: _DBBackedDispatcher()
        app.dependency_overrides[get_dense_retriever] = lambda: _DBBackedDenseRetriever()
        app.dependency_overrides[get_evidence_grader] = lambda: _AlwaysSufficientGrader()
        app.dependency_overrides[get_query_rewriter] = lambda: _NoOpRewriter()
        app.dependency_overrides[get_llm] = lambda: _GroundedStubLLM()
        app.dependency_overrides[get_citation_verifier] = lambda: CitationVerifier()

        client = TestClient(app)

        # 1. Health check
        self.assertEqual(client.get("/health").json(), {"status": "ok"})

        # 2. Upload document -> completed -> listed & detail
        pdf_bytes = _make_pdf_bytes(["Hybrid retrieval fuses BM25 and dense rankings using RRF."])
        up_resp = client.post(
            "/documents",
            headers=auth_headers,
            files={"file": ("fusion.pdf", pdf_bytes, "application/pdf")},
            data={"doc_id": "fusion_doc", "title": "Fusion Paper"},
        )
        self.assertEqual(up_resp.status_code, 202)
        uploaded_doc_id = up_resp.json()["doc_id"]
        self.assertTrue(uploaded_doc_id.startswith("fusion_doc_"))
        self.assertEqual(
            client.get(f"/documents/{uploaded_doc_id}/status", headers=auth_headers).json()["status"],
            "completed",
        )
        self.assertEqual(client.get("/documents", headers=auth_headers).json()["total"], 1)

        # 3. Create conversation & ask agent question citing uploaded document
        convo_id = client.post("/conversations", headers=auth_headers, json={"title": "Fusion Q&A"}).json()["id"]
        turn_resp = client.post(
            f"/conversations/{convo_id}/messages",
            headers=auth_headers,
            json={"role": "user", "content": "How does hybrid retrieval fuse rankings?"},
        )
        self.assertEqual(turn_resp.status_code, 201)
        turn = turn_resp.json()
        self.assertFalse(turn["abstained"])
        self.assertEqual(len(turn["citations"]), 1)
        self.assertEqual(turn["citations"][0]["doc_id"], uploaded_doc_id)
        self.assertEqual(turn["citations"][0]["document_title"], "Fusion Paper")
        self.assertEqual(turn["citations"][0]["citation_number"], 1)

        # 4. Authenticated /chat endpoint retrieves user's private doc and shared benchmarks
        chat_resp = client.post("/chat", headers=auth_headers, json={"question": "What does Fusion Paper say?", "top_k": 3})
        self.assertEqual(chat_resp.status_code, 200)
        self.assertEqual(chat_resp.json()["citations"][0]["doc_id"], uploaded_doc_id)

        # 5. Authenticated evaluations endpoints read shared runs cleanly without modifying rows
        self.assertEqual(client.get("/evaluations", headers=auth_headers).json()["total"], 1)
        self.assertEqual(client.get(f"/evaluations/{run_id}/summary", headers=auth_headers).json()["paired_comparison"]["common_ok_question_count"], 1)
        self.assertEqual(client.get(f"/evaluations/{run_id}/questions", headers=auth_headers).json()["total"], 1)

        # 6. Delete document & conversation cleanly
        self.assertTrue(client.delete(f"/documents/{uploaded_doc_id}", headers=auth_headers).json()["deleted"])
        self.assertTrue(client.delete(f"/conversations/{convo_id}", headers=auth_headers).json()["deleted"])

    def test_consistent_503_on_database_errors_across_all_phase8_routers(self) -> None:
        settings = Settings(
            _env_file=None,
            app_env="test",
            jwt_secret_key=secrets.token_urlsafe(48),
        )
        token, _ = create_access_token(
            user_id=uuid.uuid4(),
            token_version=0,
            settings=settings,
        )
        auth_headers = {"Authorization": f"Bearer {token}"}
        app = create_app()

        class _BrokenDB:
            def get_bind(self):
                return None

            def execute(self, *_args, **_kwargs):
                raise OperationalError("SELECT 1", {}, Exception("db down"))

            def get(self, *_args, **_kwargs):
                raise OperationalError("SELECT 1", {}, Exception("db down"))

            def rollback(self) -> None:
                return None

        app.dependency_overrides[get_db] = lambda: _BrokenDB()
        app.dependency_overrides[get_settings] = lambda: settings
        client = TestClient(app)

        sample_uuid = uuid.uuid4()
        for method, path in (
            ("GET", "/documents"),
            ("GET", "/documents/any_doc"),
            ("GET", "/documents/any_doc/status"),
            ("DELETE", "/documents/any_doc"),
            ("GET", "/conversations"),
            ("POST", "/conversations"),
            ("GET", f"/conversations/{sample_uuid}"),
            ("DELETE", f"/conversations/{sample_uuid}"),
            ("GET", f"/conversations/{sample_uuid}/messages"),
            ("GET", f"/conversations/{sample_uuid}/messages/{sample_uuid}"),
            ("GET", "/evaluations"),
            ("GET", f"/evaluations/{sample_uuid}"),
            ("GET", f"/evaluations/{sample_uuid}/summary"),
            ("GET", f"/evaluations/{sample_uuid}/questions"),
        ):
            with self.subTest(method=method, path=path):
                resp = client.request(
                    method,
                    path,
                    headers=auth_headers,
                )
                self.assertEqual(resp.status_code, 503)
                self.assertIn("detail", resp.json())

    def test_openapi_schema_has_all_routes_summaries_and_error_responses(self) -> None:
        client = TestClient(create_app())
        schema = client.get("/openapi.json").json()
        paths = schema["paths"]

        expected_operations = {
            "/health": {"get": {"200"}},
            "/auth/register": {"post": {"201", "409", "422", "503"}},
            "/auth/login": {"post": {"200", "401", "422", "503"}},
            "/auth/me": {"get": {"200", "401", "503"}},
            "/chat": {"post": {"200", "401", "422", "502", "503"}},
            "/documents": {"get": {"200", "401", "422", "503"}, "post": {"202", "400", "401", "409", "413", "422", "503"}},
            "/documents/compare": {"post": {"200", "401", "404", "422", "502", "503"}},
            "/documents/{doc_id}": {"get": {"200", "401", "404", "422", "503"}, "delete": {"200", "401", "403", "404", "409", "422", "503"}},
            "/documents/{doc_id}/status": {"get": {"200", "401", "404", "422", "503"}},
            "/conversations": {"get": {"200", "401", "422", "503"}, "post": {"201", "401", "422", "503"}},
            "/conversations/{conversation_id}": {"get": {"200", "401", "404", "422", "503"}, "delete": {"200", "401", "404", "422", "503"}},
            "/conversations/{conversation_id}/messages": {"get": {"200", "401", "404", "422", "503"}, "post": {"201", "401", "404", "422", "502", "503"}},
            "/conversations/{conversation_id}/messages/{message_id}": {"get": {"200", "401", "404", "422", "503"}},
            "/evaluations": {"get": {"200", "401", "422", "503"}},
            "/evaluations/{run_id}": {"get": {"200", "401", "404", "422", "503"}},
            "/evaluations/{run_id}/summary": {"get": {"200", "401", "404", "422", "503"}},
            "/evaluations/{run_id}/questions": {"get": {"200", "401", "404", "422", "503"}},
        }

        self.assertEqual(set(paths.keys()), set(expected_operations.keys()))
        for path, methods_spec in expected_operations.items():
            self.assertEqual(set(paths[path].keys()), set(methods_spec.keys()))
            for method, required_codes in methods_spec.items():
                op = paths[path][method]
                self.assertTrue(op.get("summary"), f"Missing OpenAPI summary on {method.upper()} {path}")
                self.assertTrue(
                    required_codes.issubset(set(op.get("responses", {}).keys())),
                    f"Missing responses on {method.upper()} {path}: {op.get('responses', {}).keys()}",
                )


if __name__ == "__main__":
    unittest.main()
