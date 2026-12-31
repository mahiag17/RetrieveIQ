"""Unit tests for DenseRetriever with mocked embeddings/Qdrant and SQLite DB."""

from __future__ import annotations

import sys
import unittest
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import event
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.base import Base  # noqa: E402
from app.db.models import Document, DocumentChunk  # noqa: E402
from app.db.session import create_db_engine  # noqa: E402
from app.retrieval.dense import DenseRetrievalError, DenseRetriever  # noqa: E402


class _FakeEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, query: str) -> np.ndarray:
        self.queries.append(query)
        vec = np.zeros((384,), dtype=np.float32)
        vec[0] = 1.0
        return vec


class _FakeVectorStore:
    def __init__(self, hits: list[dict[str, Any]] | None = None, *, error: Exception | None = None) -> None:
        self.hits = hits or []
        self.error = error
        self.search_calls: list[dict[str, Any]] = []

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        doc_id: str | None = None,
        *,
        user_id: uuid.UUID | str | None = None,
        query_filter: Any | None = None,
    ) -> list[dict[str, Any]]:
        self.search_calls.append(
            {"top_k": top_k, "doc_id": doc_id, "user_id": user_id, "dim": len(query_vector)}
        )
        if self.error is not None:
            raise self.error
        filtered = [
            h for h in self.hits if doc_id is None or h["doc_id"] == doc_id
        ]
        return filtered[:top_k]

    def search_benchmark_unrestricted(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        doc_id: str | None = None,
        *,
        trusted_benchmark: bool = True,
    ) -> list[dict[str, Any]]:
        return self.search(query_vector, top_k=top_k, doc_id=doc_id, user_id=uuid.uuid4())


def _make_sqlite_factory() -> tuple[Any, sessionmaker[Session]]:
    eng = create_db_engine("sqlite:///:memory:")

    @event.listens_for(eng, "connect")
    def _fk_on(dbapi_conn, _record) -> None:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=eng)
    return eng, sessionmaker(
        bind=eng,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
        class_=Session,
    )


class TestDenseRetriever(unittest.TestCase):
    """Verify DenseRetriever Qdrant search + PostgreSQL hydration behavior."""

    def test_retrieve_hydrates_text_and_metadata_from_database(self) -> None:
        """Verify Qdrant hits hydrate exact chunk text, title, and 1-based page from DB."""
        eng, factory = _make_sqlite_factory()
        try:
            with factory() as session:
                doc = Document(
                    user_id=None,
                    is_shared=True,
                    doc_id="attention_is_all_you_need",
                    title="Attention Is All You Need",
                    filename="attention_is_all_you_need.pdf",
                    file_path="backend/data/papers/attention_is_all_you_need.pdf",
                    page_count=15,
                    status="completed",
                )
                session.add(doc)
                session.flush()
                c1 = DocumentChunk(
                    chunk_id="att_p0003_c0000_111111111111",
                    document_id=doc.id,
                    doc_id="attention_is_all_you_need",
                    page=3,
                    text="The encoder is composed of a stack of N = 6 identical layers.",
                )
                c2 = DocumentChunk(
                    chunk_id="att_p0004_c0000_222222222222",
                    document_id=doc.id,
                    doc_id="attention_is_all_you_need",
                    page=4,
                    text="Scaled Dot-Product Attention divides by sqrt(d_k).",
                )
                session.add_all([c1, c2])
                session.commit()

                embedder = _FakeEmbedder()
                # Note: Qdrant hits intentionally lack text and document_title.
                store = _FakeVectorStore(
                    hits=[
                        {
                            "chunk_id": "att_p0004_c0000_222222222222",
                            "doc_id": "attention_is_all_you_need",
                            "page": 4,
                            "score": 0.94,
                        },
                        {
                            "chunk_id": "att_p0003_c0000_111111111111",
                            "doc_id": "attention_is_all_you_need",
                            "page": 3,
                            "score": 0.87,
                        },
                    ]
                )

                retriever = DenseRetriever(embedder=embedder, vector_store=store)  # type: ignore[arg-type]
                passages = retriever.retrieve(
                    "How does scaled dot-product attention work?",
                    session,
                    user_id=uuid.uuid4(),
                    top_k=2,
                )

                self.assertEqual(embedder.queries, ["How does scaled dot-product attention work?"])
                self.assertEqual(store.search_calls[0]["top_k"], 2)
                self.assertEqual(len(passages), 2)

                self.assertEqual(passages[0]["chunk_id"], "att_p0004_c0000_222222222222")
                self.assertEqual(passages[0]["doc_id"], "attention_is_all_you_need")
                self.assertEqual(passages[0]["document_title"], "Attention Is All You Need")
                self.assertEqual(passages[0]["page"], 4)
                self.assertEqual(passages[0]["text"], "Scaled Dot-Product Attention divides by sqrt(d_k).")
                self.assertAlmostEqual(passages[0]["score"], 0.94, places=5)

                self.assertEqual(passages[1]["chunk_id"], "att_p0003_c0000_111111111111")
                self.assertEqual(passages[1]["page"], 3)
        finally:
            eng.dispose()

    def test_empty_retrieval_returns_empty_list(self) -> None:
        """Verify empty Qdrant search returns [] cleanly."""
        eng, factory = _make_sqlite_factory()
        try:
            with factory() as session:
                retriever = DenseRetriever(
                    embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                    vector_store=_FakeVectorStore(hits=[]),  # type: ignore[arg-type]
                )
                self.assertEqual(
                    retriever.retrieve("unmatched question", session, user_id=uuid.uuid4()),
                    [],
                )
        finally:
            eng.dispose()

    def test_missing_db_chunk_is_safely_skipped(self) -> None:
        """Verify stale Qdrant hits missing in PostgreSQL are skipped without crashing."""
        eng, factory = _make_sqlite_factory()
        try:
            with factory() as session:
                store = _FakeVectorStore(
                    hits=[
                        {
                            "chunk_id": "missing_chunk_id",
                            "doc_id": "bert",
                            "page": 1,
                            "score": 0.91,
                        }
                    ]
                )
                retriever = DenseRetriever(
                    embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                    vector_store=store,  # type: ignore[arg-type]
                )
                self.assertEqual(
                    retriever.retrieve("What is BERT?", session, user_id=uuid.uuid4()),
                    [],
                )
        finally:
            eng.dispose()

    def test_vector_store_error_raises_dense_retrieval_error(self) -> None:
        """Verify vector store failures surface as DenseRetrievalError."""
        from app.retrieval.vector_store import VectorStoreError

        eng, factory = _make_sqlite_factory()
        try:
            with factory() as session:
                retriever = DenseRetriever(
                    embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                    vector_store=_FakeVectorStore(error=VectorStoreError("qdrant down")),  # type: ignore[arg-type]
                )
                with self.assertRaises(DenseRetrievalError):
                    retriever.retrieve("What is RAG?", session, user_id=uuid.uuid4())
        finally:
            eng.dispose()


if __name__ == "__main__":
    unittest.main()
