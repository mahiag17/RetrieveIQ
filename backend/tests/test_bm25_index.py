"""Unit tests for BM25Retriever with isolated SQLite DB and mocked DB failure."""

from __future__ import annotations

import sys
import unittest
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.base import Base  # noqa: E402
from app.db.models import Document, DocumentChunk  # noqa: E402
from app.db.session import create_db_engine  # noqa: E402
from app.retrieval.bm25_index import (  # noqa: E402
    BM25RetrievalError,
    BM25Retriever,
    tokenize_text,
)


def _make_sqlite_factory() -> tuple[Any, sessionmaker[Session]]:
    eng = create_db_engine("sqlite:///:memory:")

    @event.listens_for(eng, "connect")
    def _fk_on(dbapi_conn, _record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(eng)
    return eng, sessionmaker(bind=eng, autoflush=False, autocommit=False, future=True)


def _seed_corpus(factory: sessionmaker[Session]) -> None:
    with factory() as session:
        d1 = Document(
            user_id=None,
            is_shared=True,
            doc_id="attention_is_all_you_need",
            title="Attention Is All You Need",
            filename="attention_is_all_you_need.pdf",
            file_path="backend/data/papers/attention_is_all_you_need.pdf",
            page_count=15,
            status="completed",
        )
        d2 = Document(
            user_id=None,
            is_shared=True,
            doc_id="rag",
            title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            filename="rag.pdf",
            file_path="backend/data/papers/rag.pdf",
            page_count=19,
            status="completed",
        )
        d3 = Document(
            user_id=None,
            is_shared=True,
            doc_id="bm25_notes",
            title="Okapi BM25 Scoring Notes",
            filename="bm25_notes.pdf",
            file_path="backend/data/papers/bm25_notes.pdf",
            page_count=4,
            status="completed",
        )
        session.add_all([d1, d2, d3])
        session.flush()

        session.add_all(
            [
                DocumentChunk(
                    chunk_id="attention_p3_c0001",
                    document_id=d1.id,
                    doc_id=d1.doc_id,
                    page=3,
                    text=(
                        "Scaled dot-product attention computes weights over keys "
                        "and values. Multi-head self-attention lets the Transformer "
                        "attend to different representation subspaces."
                    ),
                ),
                DocumentChunk(
                    chunk_id="attention_p5_c0002",
                    document_id=d1.id,
                    doc_id=d1.doc_id,
                    page=5,
                    text=(
                        "Positional encodings inject sequence order information "
                        "using sine and cosine functions of different frequencies."
                    ),
                ),
                DocumentChunk(
                    chunk_id="rag_p2_c0001",
                    document_id=d2.id,
                    doc_id=d2.doc_id,
                    page=2,
                    text=(
                        "Retrieval-Augmented Generation combines parametric seq2seq "
                        "memory with a non-parametric dense vector index accessed "
                        "via Maximum Inner Product Search."
                    ),
                ),
                DocumentChunk(
                    chunk_id="rag_p4_c0002",
                    document_id=d2.id,
                    doc_id=d2.doc_id,
                    page=4,
                    text=(
                        "Dense passage retrieval (DPR) retrieves top-k Wikipedia "
                        "passages for open-domain question answering. Retrieval "
                        "improves factual precision in knowledge-intensive tasks."
                    ),
                ),
                DocumentChunk(
                    chunk_id="bm25_p1_c0001",
                    document_id=d3.id,
                    doc_id=d3.doc_id,
                    page=1,
                    text=(
                        "BM25 term frequency saturation and inverse document frequency "
                        "rank keyword matches efficiently across passage collections."
                    ),
                ),
            ]
        )
        session.commit()


class TestTokenizeText(unittest.TestCase):
    def test_tokenization_lowercases_and_splits_punctuation(self) -> None:
        self.assertEqual(
            tokenize_text("Multi-Head Self-Attention (k=8, BM25)!"),
            ["multi", "head", "self", "attention", "k", "8", "bm25"],
        )
        self.assertEqual(tokenize_text(""), [])

    def test_tokenization_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            tokenize_text(None)  # type: ignore[arg-type]


class TestBM25Retriever(unittest.TestCase):
    def setUp(self) -> None:
        self.engine, self.factory = _make_sqlite_factory()
        self.user_id = uuid.uuid4()
        _seed_corpus(self.factory)

    def tearDown(self) -> None:
        self.engine.dispose()

    def test_build_index_across_multiple_documents(self) -> None:
        retriever = BM25Retriever(session_factory=self.factory)
        self.assertFalse(retriever.is_built)
        self.assertEqual(retriever.corpus_size, 0)

        count = retriever.build_index(user_id=self.user_id)
        self.assertEqual(count, 5)
        self.assertTrue(retriever.is_built)
        self.assertEqual(retriever.corpus_size, 5)

    def test_retrieve_keyword_relevant_chunks_and_metadata(self) -> None:
        retriever = BM25Retriever(session_factory=self.factory)
        results = retriever.retrieve("Maximum Inner Product Search", user_id=self.user_id)

        self.assertEqual(len(results), 2)
        hit = results[0]
        self.assertEqual(hit["chunk_id"], "rag_p2_c0001")
        self.assertEqual(hit["doc_id"], "rag")
        self.assertEqual(
            hit["document_title"],
            "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        )
        self.assertEqual(hit["page"], 2)
        self.assertIn("Maximum Inner Product Search", hit["text"])
        self.assertIsInstance(hit["score"], float)
        self.assertGreater(hit["score"], results[1]["score"])
        self.assertGreater(hit["score"], 0.0)

    def test_ranking_orders_more_relevant_chunk_first(self) -> None:
        eng, factory = _make_sqlite_factory()
        try:
            with factory() as session:
                doc = Document(
                    user_id=None,
                    is_shared=True,
                    doc_id="ranking_doc",
                    title="Ranking Test Paper",
                    filename="ranking.pdf",
                    file_path="backend/data/papers/ranking.pdf",
                    page_count=3,
                    status="completed",
                )
                session.add(doc)
                session.flush()
                session.add_all(
                    [
                        DocumentChunk(
                            chunk_id="rank_low",
                            document_id=doc.id,
                            doc_id=doc.doc_id,
                            page=1,
                            text="Neural models appear once here alongside many unrelated words about hardware optimization and batching.",
                        ),
                        DocumentChunk(
                            chunk_id="rank_high",
                            document_id=doc.id,
                            doc_id=doc.doc_id,
                            page=2,
                            text="ColBERT late interaction retrieval uses ColBERT MaxSim scoring for retrieval.",
                        ),
                        DocumentChunk(
                            chunk_id="rank_mid",
                            document_id=doc.id,
                            doc_id=doc.doc_id,
                            page=3,
                            text="Late interaction models can accelerate retrieval over passages.",
                        ),
                    ]
                )
                session.commit()

            retriever = BM25Retriever(session_factory=factory)
            results = retriever.retrieve("ColBERT late interaction retrieval", user_id=self.user_id)
            self.assertEqual([r["chunk_id"] for r in results], ["rank_high", "rank_mid"])
            self.assertGreater(results[0]["score"], results[1]["score"])
        finally:
            eng.dispose()

    def test_top_k_limits_results(self) -> None:
        retriever = BM25Retriever(default_top_k=5, session_factory=self.factory)
        all_hits = retriever.retrieve("retrieval passage wikipedia attention", user_id=self.user_id)
        self.assertGreaterEqual(len(all_hits), 3)

        limited = retriever.retrieve("retrieval passage wikipedia attention", user_id=self.user_id, top_k=2)
        self.assertEqual(len(limited), 2)
        self.assertEqual([r["chunk_id"] for r in limited], [r["chunk_id"] for r in all_hits[:2]])

        limited_one = retriever.retrieve("retrieval passage wikipedia attention", user_id=self.user_id, top_k=1)
        self.assertEqual(len(limited_one), 1)
        self.assertEqual(limited_one[0]["chunk_id"], all_hits[0]["chunk_id"])

        default_one = BM25Retriever(default_top_k=1, session_factory=self.factory)
        default_one_hits = default_one.retrieve("retrieval passage wikipedia attention", user_id=self.user_id)
        self.assertEqual(len(default_one_hits), 1)
        self.assertEqual(default_one_hits[0]["chunk_id"], all_hits[0]["chunk_id"])

    def test_doc_id_filtering(self) -> None:
        retriever = BM25Retriever(session_factory=self.factory)
        results = retriever.retrieve("retrieval", user_id=self.user_id, doc_id="rag")
        self.assertGreaterEqual(len(results), 1)
        self.assertTrue(all(r["doc_id"] == "rag" for r in results))

        no_match = retriever.retrieve("attention", user_id=self.user_id, doc_id="nonexistent_doc")
        self.assertEqual(no_match, [])

        with self.assertRaises(ValueError):
            retriever.retrieve("attention", user_id=self.user_id, doc_id="   ")

    def test_empty_or_non_tokenizable_query_handling(self) -> None:
        retriever = BM25Retriever(session_factory=self.factory)
        for bad_query in ("", "   ", None):
            with self.assertRaises(ValueError):
                retriever.retrieve(bad_query, user_id=self.user_id)  # type: ignore[arg-type]

        self.assertEqual(retriever.retrieve("??? --- !!!", user_id=self.user_id), [])

    def test_empty_corpus_handling_and_rebuild_clears_stale_entries(self) -> None:
        eng, empty_factory = _make_sqlite_factory()
        try:
            retriever = BM25Retriever(session_factory=empty_factory)
            self.assertEqual(retriever.build_index(user_id=self.user_id), 0)
            self.assertTrue(retriever.is_built)
            self.assertEqual(retriever.retrieve("Transformer", user_id=self.user_id), [])
        finally:
            eng.dispose()

        # Verify rebuild drops previously cached chunks if DB becomes empty.
        retriever = BM25Retriever(session_factory=self.factory)
        self.assertEqual(retriever.build_index(user_id=self.user_id), 5)
        with self.factory() as session:
            session.query(DocumentChunk).delete()
            session.commit()

        self.assertEqual(retriever.rebuild(user_id=self.user_id), 0)
        self.assertEqual(retriever.corpus_size, 0)
        self.assertEqual(retriever.retrieve("attention", user_id=self.user_id), [])

    def test_invalid_top_k_raises_value_error(self) -> None:
        for invalid in (0, -3, True, False, 1.5, "5"):
            with self.assertRaises(ValueError):
                BM25Retriever(default_top_k=invalid, session_factory=self.factory)  # type: ignore[arg-type]

        retriever = BM25Retriever(session_factory=self.factory)
        for invalid in (0, -1, -5, False, True, 2.5, "2"):
            with self.assertRaises(ValueError):
                retriever.retrieve("attention", user_id=self.user_id, top_k=invalid)  # type: ignore[arg-type]

    def test_auto_refresh_detects_newly_indexed_chunks(self) -> None:
        retriever = BM25Retriever(session_factory=self.factory)
        self.assertEqual(retriever.retrieve("quantization", user_id=self.user_id), [])

        with self.factory() as session:
            doc = session.query(Document).filter(Document.doc_id == "bm25_notes").one()
            session.add(
                DocumentChunk(
                    chunk_id="bm25_p2_c0002",
                    document_id=doc.id,
                    doc_id=doc.doc_id,
                    page=2,
                    text="Scalar quantization compresses dense vectors in Qdrant.",
                )
            )
            session.commit()

        refreshed_hits = retriever.retrieve("quantization", user_id=self.user_id)
        self.assertEqual(len(refreshed_hits), 1)
        self.assertEqual(refreshed_hits[0]["chunk_id"], "bm25_p2_c0002")
        self.assertEqual(refreshed_hits[0]["page"], 2)
        self.assertEqual(refreshed_hits[0]["document_title"], "Okapi BM25 Scoring Notes")

    def test_database_failure_raises_bm25_retrieval_error(self) -> None:
        class _FailingSession:
            def __enter__(self) -> "_FailingSession":
                return self

            def __exit__(self, exc_type, exc, tb) -> bool:
                return False

            def execute(self, *_args: Any, **_kwargs: Any) -> Any:
                raise OperationalError("SELECT 1", {}, Exception("connection refused"))

        retriever = BM25Retriever(session_factory=_FailingSession)  # type: ignore[arg-type]
        with self.assertRaises(BM25RetrievalError):
            retriever.build_index(user_id=self.user_id)
        with self.assertRaises(BM25RetrievalError):
            retriever.retrieve("attention", user_id=self.user_id)


if __name__ == "__main__":
    unittest.main()
