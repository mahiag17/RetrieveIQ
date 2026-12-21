"""Unit tests for RetrieveIQ's full PDF ingestion pipeline and CLI script."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pymupdf
from qdrant_client.http import models as qmodels
from sqlalchemy import event, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.base import Base  # noqa: E402
from app.db.models import Document, DocumentChunk  # noqa: E402
from app.db.session import create_db_engine  # noqa: E402
from app.ingestion.pipeline import (  # noqa: E402
    STATUS_COMPLETED,
    STATUS_FAILED,
    IngestionError,
    ingest_pdf,
)
from app.retrieval.embedder import EmbeddingGenerator  # noqa: E402
from app.retrieval.vector_store import (  # noqa: E402
    ALLOWED_PAYLOAD_KEYS,
    QdrantVectorStore,
    chunk_id_to_point_id,
)
from scripts import ingest_papers  # noqa: E402


class _FakeModel:
    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.encode_calls = 0

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, sentences: list[str], **_kwargs: Any) -> np.ndarray:
        self.encode_calls += 1
        vecs = np.zeros((len(sentences), self.dim), dtype=np.float32)
        for i, text in enumerate(sentences):
            vecs[i, (len(text) + i) % self.dim] = 1.0
        return vecs


class _FakeQdrantClient:
    def __init__(self, *, fail_upsert_times: int = 0) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.deleted_doc_ids: list[str] = []
        self.fail_upsert_times = fail_upsert_times

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(self, collection_name: str, vectors_config: qmodels.VectorParams) -> None:
        self.collections[collection_name] = {
            "vectors_config": vectors_config,
            "points": {},
        }

    def get_collection(self, collection_name: str) -> Any:
        entry = self.collections[collection_name]
        return SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors=entry["vectors_config"])),
            points_count=len(entry["points"]),
        )

    def upsert(self, collection_name: str, points: list[qmodels.PointStruct], wait: bool = True) -> None:
        if self.fail_upsert_times > 0:
            self.fail_upsert_times -= 1
            raise ConnectionError("Simulated Qdrant upsert outage")
        store = self.collections[collection_name]["points"]
        for point in points:
            store[point.id] = point

    def delete(self, collection_name: str, points_selector: qmodels.FilterSelector, wait: bool = True) -> None:
        store = self.collections[collection_name]["points"]
        target_doc_id = points_selector.filter.must[0].match.value
        self.deleted_doc_ids.append(target_doc_id)
        for pid in [p for p, pt in store.items() if pt.payload.get("doc_id") == target_doc_id]:
            del store[pid]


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


def _create_sample_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


class TestIngestionPipeline(unittest.TestCase):
    """Isolated end-to-end tests for ``ingest_pdf`` and ``ingest_papers`` CLI."""

    def test_end_to_end_ingestion_preserves_metadata_and_links(self) -> None:
        """Verify PDF -> DB -> Embeddings -> Qdrant preserves exact chunk_id/doc_id/page."""
        eng, factory = _make_sqlite_factory()
        fake_qdrant = _FakeQdrantClient()
        fake_model = _FakeModel(dim=384)
        embedder = EmbeddingGenerator(batch_size=2, model_loader=lambda *_: fake_model)
        store = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=fake_qdrant)

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                pdf_path = _create_sample_pdf(
                    Path(tmp_dir) / "sample_paper.pdf",
                    [
                        "Page one content describing neural retrieval architectures.",
                        "Page two content describing exact page-level citations.",
                    ],
                )
                with factory() as session:
                    result = ingest_pdf(
                        pdf_path=pdf_path,
                        doc_id="sample_paper",
                        title="Sample Paper",
                        db_session=session,
                        embedder=embedder,
                        vector_store=store,
                    )

                    self.assertEqual(result.status, STATUS_COMPLETED)
                    self.assertEqual(result.pages_extracted, 2)
                    self.assertEqual(result.chunks_created, 2)
                    self.assertEqual(result.embeddings_generated, 2)
                    self.assertEqual(result.vectors_upserted, 2)

                    doc_row = session.execute(
                        select(Document).where(Document.doc_id == "sample_paper")
                    ).scalar_one()
                    self.assertEqual(doc_row.title, "Sample Paper")
                    self.assertEqual(doc_row.filename, "sample_paper.pdf")
                    self.assertEqual(doc_row.page_count, 2)
                    self.assertEqual(doc_row.status, STATUS_COMPLETED)

                    db_chunks = session.execute(
                        select(DocumentChunk).where(DocumentChunk.doc_id == "sample_paper")
                    ).scalars().all()
                    self.assertEqual(len(db_chunks), 2)
                    self.assertEqual({c.page for c in db_chunks}, {1, 2})

                    points = fake_qdrant.collections["retrieveiq_chunks"]["points"]
                    self.assertEqual(len(points), 2)
                    for db_chunk in db_chunks:
                        pid = chunk_id_to_point_id(db_chunk.chunk_id)
                        self.assertIn(pid, points)
                        payload = points[pid].payload
                        self.assertEqual(set(payload.keys()), ALLOWED_PAYLOAD_KEYS)
                        self.assertNotIn("text", payload)
                        self.assertEqual(payload["chunk_id"], db_chunk.chunk_id)
                        self.assertEqual(payload["doc_id"], "sample_paper")
                        self.assertEqual(payload["page"], db_chunk.page)
        finally:
            eng.dispose()

    def test_repeated_ingestion_is_idempotent_and_clears_stale_vectors(self) -> None:
        """Verify re-running ingestion creates no duplicate DB rows or Qdrant points."""
        eng, factory = _make_sqlite_factory()
        fake_qdrant = _FakeQdrantClient()
        embedder = EmbeddingGenerator(model_loader=lambda *_: _FakeModel())
        store = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=fake_qdrant)

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                pdf_path = _create_sample_pdf(
                    Path(tmp_dir) / "repeat.pdf",
                    ["Repeated ingestion sentence one. " * 10],
                )
                with factory() as session:
                    first = ingest_pdf(
                        pdf_path=pdf_path,
                        doc_id="repeat_doc",
                        db_session=session,
                        embedder=embedder,
                        vector_store=store,
                        chunk_size=120,
                        chunk_overlap=20,
                    )
                    second = ingest_pdf(
                        pdf_path=pdf_path,
                        doc_id="repeat_doc",
                        db_session=session,
                        embedder=embedder,
                        vector_store=store,
                        chunk_size=120,
                        chunk_overlap=20,
                    )

                    self.assertEqual(first.chunks_created, second.chunks_created)
                    self.assertEqual(
                        session.execute(select(Document)).scalars().all().__len__(),
                        1,
                    )
                    self.assertEqual(
                        session.execute(select(DocumentChunk)).scalars().all().__len__(),
                        first.chunks_created,
                    )
                    self.assertEqual(
                        len(fake_qdrant.collections["retrieveiq_chunks"]["points"]),
                        first.chunks_created,
                    )
                    self.assertEqual(fake_qdrant.deleted_doc_ids, ["repeat_doc", "repeat_doc"])

                    # Re-ingesting with a larger chunk size removes obsolete DB chunks and Qdrant points.
                    third = ingest_pdf(
                        pdf_path=pdf_path,
                        doc_id="repeat_doc",
                        db_session=session,
                        embedder=embedder,
                        vector_store=store,
                        chunk_size=1000,
                        chunk_overlap=50,
                    )
                    self.assertEqual(third.chunks_created, 1)
                    self.assertEqual(len(session.execute(select(DocumentChunk)).scalars().all()), 1)
                    self.assertEqual(len(fake_qdrant.collections["retrieveiq_chunks"]["points"]), 1)
        finally:
            eng.dispose()

    def test_corrupt_and_empty_pdf_handling(self) -> None:
        """Verify corrupt and empty PDFs raise IngestionError cleanly."""
        eng, factory = _make_sqlite_factory()
        embedder = EmbeddingGenerator(model_loader=lambda *_: _FakeModel())
        store = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=_FakeQdrantClient())

        try:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
                corrupt = Path(tmp_dir) / "corrupt.pdf"
                corrupt.write_bytes(b"corrupt pdf bytes")
                empty = _create_sample_pdf(Path(tmp_dir) / "empty.pdf", [""])

                with factory() as session:
                    with self.assertRaises(IngestionError) as ctx_corrupt:
                        ingest_pdf(corrupt, "corrupt_doc", session, embedder, store)
                    self.assertEqual(ctx_corrupt.exception.stage, "load_pdf")

                    with self.assertRaises(IngestionError) as ctx_empty:
                        ingest_pdf(empty, "empty_doc", session, embedder, store)
                    self.assertEqual(ctx_empty.exception.stage, "load_pdf")

                    self.assertEqual(len(session.execute(select(Document)).scalars().all()), 0)
        finally:
            eng.dispose()

    def test_database_failure_raises_ingestion_error_and_skips_qdrant(self) -> None:
        """Verify PostgreSQL persistence errors abort before Qdrant upsert."""
        eng, factory = _make_sqlite_factory()
        fake_qdrant = _FakeQdrantClient()
        embedder = EmbeddingGenerator(model_loader=lambda *_: _FakeModel())
        store = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=fake_qdrant)

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                pdf_path = _create_sample_pdf(Path(tmp_dir) / "dbfail.pdf", ["Valid text."])
                with factory() as session:
                    with patch(
                        "app.ingestion.pipeline._upsert_document_and_chunks",
                        side_effect=OperationalError("INSERT", {}, Exception("db down")),
                    ):
                        with self.assertRaises(IngestionError) as ctx:
                            ingest_pdf(pdf_path, "dbfail_doc", session, embedder, store)
                    self.assertEqual(ctx.exception.stage, "postgres_upsert")
                    self.assertFalse(store.collection_exists())
        finally:
            eng.dispose()

    def test_qdrant_failure_marks_failed_and_retry_succeeds(self) -> None:
        """Verify Qdrant failure marks doc failed and subsequent retry completes cleanly."""
        eng, factory = _make_sqlite_factory()
        fake_qdrant = _FakeQdrantClient(fail_upsert_times=1)
        embedder = EmbeddingGenerator(model_loader=lambda *_: _FakeModel())
        store = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=fake_qdrant)

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                pdf_path = _create_sample_pdf(Path(tmp_dir) / "retry.pdf", ["Retryable content."])
                with factory() as session:
                    with self.assertRaises(IngestionError) as ctx:
                        ingest_pdf(pdf_path, "retry_doc", session, embedder, store)
                    self.assertEqual(ctx.exception.stage, "qdrant_upsert")

                    failed_doc = session.execute(
                        select(Document).where(Document.doc_id == "retry_doc")
                    ).scalar_one()
                    self.assertEqual(failed_doc.status, STATUS_FAILED)

                    # Retry succeeds once Qdrant recovers.
                    result = ingest_pdf(pdf_path, "retry_doc", session, embedder, store)
                    self.assertEqual(result.status, STATUS_COMPLETED)

                    recovered_doc = session.execute(
                        select(Document).where(Document.doc_id == "retry_doc")
                    ).scalar_one()
                    self.assertEqual(recovered_doc.status, STATUS_COMPLETED)
                    self.assertEqual(len(fake_qdrant.collections["retrieveiq_chunks"]["points"]), 1)
        finally:
            eng.dispose()

    def test_cli_single_pdf_processing(self) -> None:
        """Verify ingest_papers.py --file processes exactly one target PDF."""
        eng, factory = _make_sqlite_factory()
        fake_qdrant = _FakeQdrantClient()
        fake_embedder = EmbeddingGenerator(model_loader=lambda *_: _FakeModel())
        fake_store = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=fake_qdrant)

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                papers_dir = Path(tmp_dir)
                _create_sample_pdf(papers_dir / "one.pdf", ["First paper text."])
                _create_sample_pdf(papers_dir / "two.pdf", ["Second paper text."])

                buf = io.StringIO()
                with (
                    patch.object(ingest_papers, "SessionLocal", factory),
                    patch.object(ingest_papers, "EmbeddingGenerator", return_value=fake_embedder),
                    patch.object(ingest_papers, "QdrantVectorStore", return_value=fake_store),
                    redirect_stdout(buf),
                ):
                    exit_code = ingest_papers.main(
                        ["--papers-dir", str(papers_dir), "--file", "one.pdf"]
                    )

                self.assertEqual(exit_code, 0)
                self.assertIn("PDFs processed:       1 (succeeded=1, failed=0)", buf.getvalue())
                with factory() as session:
                    docs = session.execute(select(Document)).scalars().all()
                    self.assertEqual([d.doc_id for d in docs], ["one"])
        finally:
            eng.dispose()

    def test_nul_bytes_are_sanitized_before_chunking_and_persistence(self) -> None:
        """Verify NUL (0x00) bytes in extracted PDF text are stripped safely."""
        eng, factory = _make_sqlite_factory()
        fake_qdrant = _FakeQdrantClient()
        embedder = EmbeddingGenerator(model_loader=lambda *_: _FakeModel())
        store = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=fake_qdrant)

        try:
            with patch(
                "app.ingestion.pipeline.load_pdf",
                return_value=[{"doc_id": "nul_doc", "page": 1, "text": "Formula\x00 with NUL\x00 byte."}],
            ):
                with factory() as session:
                    result = ingest_pdf(
                        pdf_path=Path("dummy.pdf"),
                        doc_id="nul_doc",
                        db_session=session,
                        embedder=embedder,
                        vector_store=store,
                    )
                    self.assertEqual(result.status, STATUS_COMPLETED)
                    chunk = session.execute(select(DocumentChunk)).scalar_one()
                    self.assertNotIn("\x00", chunk.text)
                    self.assertEqual(chunk.text, "Formula with NUL byte.")
        finally:
            eng.dispose()


if __name__ == "__main__":
    unittest.main()
