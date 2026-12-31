"""Focused Stage 3 tests for hardened background ingestion, cleanup, and concurrency."""

from __future__ import annotations

import io
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pymupdf
from fastapi import UploadFile
from sqlalchemy import event, select
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.base import Base  # noqa: E402
from app.db.models import Document, DocumentChunk, User  # noqa: E402
from app.db.session import create_db_engine  # noqa: E402
from app.ingestion.pipeline import (  # noqa: E402
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_PROCESSING,
)
from app.retrieval.vector_store import VectorStoreError  # noqa: E402
from app.services.documents import (  # noqa: E402
    delete_document_and_data,
    prepare_and_create_pending_document,
    run_document_ingestion_task,
)


def _pdf_bytes(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text in pages_text:
            page = doc.new_page()
            page.insert_text((72, 72), text)
        return doc.tobytes()
    finally:
        doc.close()


class _FakeEmbedder:
    batch_size = 1

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 384), dtype=np.float32)


class _FakeVectorStore:
    def __init__(
        self,
        *,
        fail_after_batches: int | None = None,
        fail_delete: bool = False,
        fail_delete_after_calls: int | None = None,
    ) -> None:
        self.fail_after_batches = fail_after_batches
        self.fail_delete = fail_delete
        self.fail_delete_after_calls = fail_delete_after_calls
        self.upsert_calls = 0
        self.delete_calls = 0
        self.deleted_doc_ids: list[str] = []
        self.stored_by_doc: dict[str, list[dict[str, Any]]] = {}

    def ensure_collection(self) -> bool:
        return True

    def delete_by_doc_id(self, doc_id: str) -> None:
        self.delete_calls += 1
        self.deleted_doc_ids.append(doc_id)
        if self.fail_delete or (
            self.fail_delete_after_calls is not None
            and self.delete_calls > self.fail_delete_after_calls
        ):
            raise VectorStoreError("Cleanup delete outage (Bearer supersecrettoken)")
        self.stored_by_doc.pop(doc_id, None)

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: Any,
        batch_size: int = 64,
    ) -> int:
        self.upsert_calls += 1
        if self.fail_after_batches is not None and self.upsert_calls > self.fail_after_batches:
            raise VectorStoreError(
                "Batch 2 upsert failed against postgresql://user:secretpass@localhost:5432/db"
            )
        for c in chunks:
            self.stored_by_doc.setdefault(c["doc_id"], []).append(dict(c))
        return len(chunks)


class TestBackgroundIngestionHardening(unittest.TestCase):
    """Cover Stage 3 lifecycle transitions, session safety, partial cleanup, and concurrency."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.db_path = self.tmp_path / "hardening.db"
        self.upload_dir = self.tmp_path / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)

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
        with self.SessionFactory() as db:
            self.owner = User(
                email="hardening-owner@retrieveiq.local",
                password_hash="!disabled-test!",
                is_active=True,
                role="user",
                token_version=0,
            )
            db.add(self.owner)
            db.commit()
            db.refresh(self.owner)
        self.doc_uuids: dict[str, Any] = {}

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _seed_doc(
        self,
        doc_id: str,
        *,
        status: str = STATUS_PENDING,
        error_message: str | None = None,
        pdf_path: Path | None = None,
        pages: list[str] | None = None,
        user_id: Any = ...,
        is_shared: bool = False,
    ) -> Path:
        target = pdf_path or (self.upload_dir / f"{doc_id}.pdf")
        target.write_bytes(_pdf_bytes(pages or ["Page one text.", "Page two text."]))
        resolved_user_id = self.owner.id if user_id is ... else user_id
        with self.SessionFactory() as db:
            doc = Document(
                user_id=resolved_user_id,
                is_shared=is_shared,
                doc_id=doc_id,
                title=f"Title {doc_id}",
                filename=target.name,
                file_path=str(target),
                page_count=len(pages or ["p1", "p2"]),
                status=status,
                error_message=error_message,
            )
            db.add(doc)
            db.commit()
            db.refresh(doc)
            self.doc_uuids[doc_id] = doc.id
        return target

    def test_successful_ingestion_transitions_status_clears_stale_error_and_closes_session(self) -> None:
        pdf_path = self._seed_doc(
            "retry_doc",
            status=STATUS_FAILED,
            error_message="Previous transient failure",
        )
        observed_statuses: list[str] = []
        created_sessions: list[Session] = []
        closed_flags: list[bool] = []

        def tracked_factory() -> Session:
            sess = self.SessionFactory()
            created_sessions.append(sess)
            orig_close = sess.close

            def wrapped_close() -> None:
                closed_flags.append(True)
                orig_close()

            sess.close = wrapped_close  # type: ignore[method-assign]
            return sess

        from app.services import documents as doc_svc

        orig_ingest = doc_svc.ingest_pdf

        def spy_ingest(*args: Any, **kwargs: Any):
            with self.SessionFactory() as observer:
                row = observer.execute(
                    select(Document).where(Document.doc_id == "retry_doc")
                ).scalar_one()
                observed_statuses.append(row.status)
                self.assertIsNone(row.error_message)
            return orig_ingest(*args, **kwargs)

        store = _FakeVectorStore()
        with patch("app.services.documents.ingest_pdf", side_effect=spy_ingest):
            run_document_ingestion_task(
                doc_id="retry_doc",
                expected_user_id=self.owner.id,
                expected_document_id=self.doc_uuids["retry_doc"],
                pdf_path=pdf_path,
                title="Title retry_doc",
                session_factory=tracked_factory,
                embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                vector_store=store,  # type: ignore[arg-type]
            )

        self.assertEqual(observed_statuses, [STATUS_PROCESSING])
        self.assertEqual(len(created_sessions), 1)
        self.assertEqual(closed_flags, [True])

        with self.SessionFactory() as db:
            doc = db.execute(select(Document).where(Document.doc_id == "retry_doc")).scalar_one()
            self.assertEqual(doc.status, STATUS_COMPLETED)
            self.assertIsNone(doc.error_message)

    def test_partial_vector_and_chunk_cleanup_and_secret_redaction_on_ingestion_error(self) -> None:
        # Unrelated existing document must remain completely untouched
        self._seed_doc("keep_doc", status=STATUS_COMPLETED)
        with self.SessionFactory() as db:
            keep_doc = db.execute(select(Document).where(Document.doc_id == "keep_doc")).scalar_one()
            db.add(
                DocumentChunk(
                    chunk_id="keep_doc_p0001_c0000_000000000000",
                    document_id=keep_doc.id,
                    doc_id="keep_doc",
                    page=1,
                    text="Existing benchmark chunk.",
                )
            )
            db.commit()

        pdf_path = self._seed_doc(
            "partial_fail_doc",
            pages=["Chunk one on page one.", "Chunk two on page two."],
        )
        # Fail after 1 batch -> batch 1 upserts, batch 2 fails!
        store = _FakeVectorStore(fail_after_batches=1)
        store.stored_by_doc["keep_doc"] = [{"chunk_id": "keep_doc_p0001_c0000_000000000000", "doc_id": "keep_doc", "page": 1}]

        run_document_ingestion_task(
            doc_id="partial_fail_doc",
            expected_user_id=self.owner.id,
            expected_document_id=self.doc_uuids["partial_fail_doc"],
            pdf_path=pdf_path,
            title="Partial Fail",
            session_factory=self.SessionFactory,
            embedder=_FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=store,  # type: ignore[arg-type]
        )

        with self.SessionFactory() as db:
            failed = db.execute(
                select(Document).where(Document.doc_id == "partial_fail_doc")
            ).scalar_one()
            self.assertEqual(failed.status, STATUS_FAILED)
            self.assertIsNotNone(failed.error_message)
            self.assertNotIn("secretpass", failed.error_message or "")
            self.assertIn("[REDACTED]", failed.error_message or "")

            # Partial chunks cleaned up for failed doc; unrelated doc preserved
            self.assertEqual(
                db.execute(
                    select(DocumentChunk).where(DocumentChunk.doc_id == "partial_fail_doc")
                ).all(),
                [],
            )
            self.assertEqual(
                len(db.execute(select(DocumentChunk).where(DocumentChunk.doc_id == "keep_doc")).all()),
                1,
            )

        self.assertNotIn("partial_fail_doc", store.stored_by_doc)
        self.assertIn("keep_doc", store.stored_by_doc)

    def test_unexpected_exception_rolls_back_session_persists_failure_and_closes(self) -> None:
        pdf_path = self._seed_doc("unexpected_doc")
        closed_flags: list[bool] = []
        rollback_calls: list[bool] = []

        def broken_ingest(*, db_session: Session, **_kwargs: Any) -> None:
            # Leave session dirty/in broken transaction before raising unexpected RuntimeError
            db_session.add(
                Document(
                    user_id=None,
                    doc_id="unexpected_doc",  # duplicate unique doc_id triggers dirty session state
                    title="Dup",
                    filename="x.pdf",
                    file_path="x.pdf",
                    page_count=1,
                    status=STATUS_PROCESSING,
                )
            )
            raise RuntimeError("Unexpected crash with AIzaFakeSecretKey123456")

        def tracked_factory() -> Session:
            sess = self.SessionFactory()
            orig_rb = sess.rollback
            orig_close = sess.close

            def wrap_rb() -> None:
                rollback_calls.append(True)
                orig_rb()

            def wrap_close() -> None:
                closed_flags.append(True)
                orig_close()

            sess.rollback = wrap_rb  # type: ignore[method-assign]
            sess.close = wrap_close  # type: ignore[method-assign]
            return sess

        with patch("app.services.documents.ingest_pdf", side_effect=broken_ingest):
            run_document_ingestion_task(
                doc_id="unexpected_doc",
                expected_user_id=self.owner.id,
                expected_document_id=self.doc_uuids["unexpected_doc"],
                pdf_path=pdf_path,
                title="Unexpected",
                session_factory=tracked_factory,
                embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                vector_store=_FakeVectorStore(),  # type: ignore[arg-type]
            )

        self.assertTrue(rollback_calls)
        self.assertEqual(closed_flags, [True])
        with self.SessionFactory() as db:
            doc = db.execute(select(Document).where(Document.doc_id == "unexpected_doc")).scalar_one()
            self.assertEqual(doc.status, STATUS_FAILED)
            self.assertIn("Unexpected crash", doc.error_message or "")
            self.assertNotIn("AIzaFakeSecretKey123456", doc.error_message or "")

    def test_cleanup_failure_does_not_hide_original_error_and_closes_session(self) -> None:
        pdf_path = self._seed_doc("cleanup_err_doc")
        failing_cleanup_store = _FakeVectorStore(
            fail_after_batches=0,
            fail_delete_after_calls=1,
        )
        closed_flags: list[bool] = []

        def tracked_factory() -> Session:
            sess = self.SessionFactory()
            orig_close = sess.close
            sess.close = lambda: (closed_flags.append(True), orig_close())[1]  # type: ignore[method-assign]
            return sess

        run_document_ingestion_task(
            doc_id="cleanup_err_doc",
            expected_user_id=self.owner.id,
            expected_document_id=self.doc_uuids["cleanup_err_doc"],
            pdf_path=pdf_path,
            title="Cleanup Err",
            session_factory=tracked_factory,
            embedder=_FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=failing_cleanup_store,  # type: ignore[arg-type]
        )

        self.assertEqual(closed_flags, [True])
        with self.SessionFactory() as db:
            doc = db.execute(
                select(Document).where(Document.doc_id == "cleanup_err_doc")
            ).scalar_one()
            self.assertEqual(doc.status, STATUS_FAILED)
            err = doc.error_message or ""
            self.assertIn("Batch 2 upsert failed", err)
            self.assertIn("cleanup warnings", err)
            self.assertNotIn("supersecrettoken", err)

    def test_partial_upload_file_cleaned_up_when_db_commit_fails(self) -> None:
        raw = _pdf_bytes(["Upload DB failure test."])
        upload = UploadFile(
            file=io.BytesIO(raw),
            filename="partial_upload.pdf",
            headers={"content-type": "application/pdf"},  # type: ignore[arg-type]
        )
        with self.SessionFactory() as db:
            with patch.object(db, "commit", side_effect=RuntimeError("Simulated DB commit outage")):
                with self.assertRaises(RuntimeError):
                    prepare_and_create_pending_document(
                        upload_file=upload,
                        db=db,
                        user_id=self.owner.id,
                        upload_dir=self.upload_dir,
                        max_upload_size_bytes=512 * 1024,
                        doc_id="partial_upload_doc",
                    )

        user_upload_dir = self.upload_dir / str(self.owner.id)
        leftover_files = list(user_upload_dir.iterdir()) if user_upload_dir.exists() else []
        self.assertEqual(leftover_files, [])

    def test_deleted_document_while_pending_skips_ingestion_without_resurrecting(self) -> None:
        pdf_path = self.upload_dir / "deleted_pending.pdf"
        pdf_path.write_bytes(_pdf_bytes(["Should never be ingested."]))
        # Note: doc row was deleted before task ran!
        store = _FakeVectorStore()
        import uuid as uuid_lib
        with patch("app.services.documents.ingest_pdf") as mock_ingest:
            run_document_ingestion_task(
                doc_id="deleted_pending",
                expected_user_id=self.owner.id,
                expected_document_id=uuid_lib.uuid4(),
                pdf_path=pdf_path,
                title="Deleted",
                session_factory=self.SessionFactory,
                embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                vector_store=store,  # type: ignore[arg-type]
            )
            mock_ingest.assert_not_called()

        with self.SessionFactory() as db:
            self.assertIsNone(
                db.execute(
                    select(Document).where(Document.doc_id == "deleted_pending")
                ).scalar_one_or_none()
            )
        self.assertEqual(store.deleted_doc_ids, [])

    def test_concurrent_duplicate_tasks_for_same_doc_id_are_blocked(self) -> None:
        pdf_path = self._seed_doc("concurrent_doc")
        entered = threading.Event()
        release = threading.Event()
        ingest_calls: list[str] = []

        from app.services import documents as doc_svc

        orig_ingest = doc_svc.ingest_pdf

        def blocking_ingest(*args: Any, **kwargs: Any):
            ingest_calls.append(kwargs["doc_id"])
            entered.set()
            release.wait(timeout=5.0)
            return orig_ingest(*args, **kwargs)

        store = _FakeVectorStore()
        with patch("app.services.documents.ingest_pdf", side_effect=blocking_ingest):
            t1 = threading.Thread(
                target=run_document_ingestion_task,
                kwargs={
                    "doc_id": "concurrent_doc",
                    "expected_user_id": self.owner.id,
                    "expected_document_id": self.doc_uuids["concurrent_doc"],
                    "pdf_path": pdf_path,
                    "title": "Concurrent",
                    "session_factory": self.SessionFactory,
                    "embedder": _FakeEmbedder(),
                    "vector_store": store,
                },
            )
            t1.start()
            self.assertTrue(entered.wait(timeout=3.0))

            # Second concurrent task for same doc_id must exit immediately without calling ingest_pdf
            run_document_ingestion_task(
                doc_id="concurrent_doc",
                expected_user_id=self.owner.id,
                expected_document_id=self.doc_uuids["concurrent_doc"],
                pdf_path=pdf_path,
                title="Concurrent",
                session_factory=self.SessionFactory,
                embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                vector_store=store,  # type: ignore[arg-type]
            )

            release.set()
            t1.join(timeout=5.0)

        self.assertEqual(ingest_calls, ["concurrent_doc"])

        # Third invocation after status=completed must also be skipped cleanly
        with patch("app.services.documents.ingest_pdf") as mock_ingest:
            run_document_ingestion_task(
                doc_id="concurrent_doc",
                expected_user_id=self.owner.id,
                expected_document_id=self.doc_uuids["concurrent_doc"],
                pdf_path=pdf_path,
                title="Concurrent",
                session_factory=self.SessionFactory,
                embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                vector_store=store,  # type: ignore[arg-type]
            )
            mock_ingest.assert_not_called()

    def test_benchmark_papers_directory_files_cannot_be_deleted_by_service(self) -> None:
        papers_dir = BACKEND_DIR / "data" / "papers"
        sample_papers = sorted(papers_dir.glob("*.pdf"))
        self.assertGreaterEqual(len(sample_papers), 1)
        protected_pdf = sample_papers[0]
        self.assertTrue(protected_pdf.is_file())

        with self.SessionFactory() as db:
            db.add(
                Document(
                    user_id=self.owner.id,
                    is_shared=False,
                    doc_id="protected_paper_ref",
                    title="Protected Paper",
                    filename=protected_pdf.name,
                    file_path=str(protected_pdf),
                    page_count=1,
                    status=STATUS_COMPLETED,
                )
            )
            db.commit()

            res = delete_document_and_data(
                db,
                doc_id="protected_paper_ref",
                user_id=self.owner.id,
                vector_store=_FakeVectorStore(),  # type: ignore[arg-type]
                upload_dir=self.upload_dir,
            )

        self.assertFalse(res["file_deleted"])
        self.assertTrue(protected_pdf.is_file())


if __name__ == "__main__":
    unittest.main()
