"""Offline Stage 10.3 tests for document ownership, upload isolation, and migration backfill."""

from __future__ import annotations

import secrets
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pymupdf
from alembic import command as alembic_command
from alembic.config import Config
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from sqlalchemy import event, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.dependencies import (  # noqa: E402
    get_db_session_factory,
    get_embedder,
    get_vector_store,
)
from app.auth import create_access_token, hash_password  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import Document, DocumentChunk, User  # noqa: E402
from app.db.session import create_db_engine, get_db  # noqa: E402
from app.ingestion.pipeline import (  # noqa: E402
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_PROCESSING,
    IngestionError,
    _mark_document_failed,
    ingest_pdf,
)
from app.main import create_app  # noqa: E402
from app.services.documents import (  # noqa: E402
    DocumentConflictError,
    DocumentForbiddenError,
    DocumentNotFoundError,
    DocumentValidationError,
    _cleanup_failed_ingestion_artifacts,
    _persist_document_failure,
    _sanitize_filename,
    delete_document_and_data,
    run_document_ingestion_task,
)


def _pdf_bytes(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for txt in pages_text:
            page = doc.new_page()
            if txt:
                page.insert_text((72, 72), txt)
        return doc.tobytes()
    finally:
        doc.close()


class _FakeEmbedder:
    batch_size = 2

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 384), dtype=np.float32)


class _FakeVectorStore:
    def __init__(self, *, fail_after_batches: int | None = None) -> None:
        self.fail_after_batches = fail_after_batches
        self.upsert_calls = 0
        self.deleted_doc_ids: list[str] = []
        self.stored_by_doc: dict[str, list[dict[str, Any]]] = {}

    def ensure_collection(self) -> bool:
        return True

    def delete_by_doc_id(self, doc_id: str) -> None:
        self.deleted_doc_ids.append(doc_id)
        self.stored_by_doc.pop(doc_id, None)

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: Any,
        batch_size: int = 64,
    ) -> int:
        self.upsert_calls += 1
        if self.fail_after_batches is not None and self.upsert_calls > self.fail_after_batches:
            raise RuntimeError("Simulated Qdrant batch outage")
        for chunk in chunks:
            self.stored_by_doc.setdefault(chunk["doc_id"], []).append(dict(chunk))
        return len(chunks)


class TestDocumentOwnershipAndUploadIsolation(unittest.TestCase):
    """Verify multi-user document isolation, shared benchmarks, and storage isolation."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.upload_dir = self.tmp_path / "uploads"
        self.papers_dir = self.tmp_path / "papers"
        self.papers_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.tmp_path / "ownership.db"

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
        self.settings = Settings(
            _env_file=None,
            app_env="test",
            jwt_secret_key=secrets.token_urlsafe(48),
            upload_dir=str(self.upload_dir),
            max_upload_size_bytes=512 * 1024,
        )
        with self.SessionFactory() as db:
            self.user_a = User(
                email="alice@retrieveiq.local",
                password_hash=hash_password("AliceStrong123!"),
                is_active=True,
                role="user",
                token_version=0,
            )
            self.user_b = User(
                email="bob@retrieveiq.local",
                password_hash=hash_password("BobStrong123!"),
                is_active=True,
                role="user",
                token_version=0,
            )
            db.add_all([self.user_a, self.user_b])
            db.commit()
            db.refresh(self.user_a)
            db.refresh(self.user_b)

        token_a, _ = create_access_token(
            user_id=self.user_a.id,
            token_version=0,
            settings=self.settings,
        )
        token_b, _ = create_access_token(
            user_id=self.user_b.id,
            token_version=0,
            settings=self.settings,
        )
        self.headers_a = {"Authorization": f"Bearer {token_a}"}
        self.headers_b = {"Authorization": f"Bearer {token_b}"}

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _make_client(
        self,
        *,
        vector_store: _FakeVectorStore | None = None,
    ) -> tuple[TestClient, _FakeVectorStore]:
        active_store = vector_store or _FakeVectorStore()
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
        app.dependency_overrides[get_embedder] = lambda: _FakeEmbedder()
        app.dependency_overrides[get_vector_store] = lambda: active_store
        app.dependency_overrides[get_settings] = lambda: self.settings
        return TestClient(app), active_store

    def _seed_shared_benchmark(self, *, doc_id: str = "bert") -> Path:
        bench_pdf = self.papers_dir / f"{doc_id}.pdf"
        bench_pdf.write_bytes(_pdf_bytes(["BERT paper content on page 1."]))
        with self.SessionFactory() as db:
            doc = Document(
                user_id=None,
                is_shared=True,
                doc_id=doc_id,
                title="BERT Paper",
                filename=f"{doc_id}.pdf",
                file_path=str(bench_pdf),
                page_count=1,
                status=STATUS_COMPLETED,
            )
            db.add(doc)
            db.flush()
            db.add(
                DocumentChunk(
                    chunk_id=f"{doc_id}_p0001_c0000_bench00000001",
                    document_id=doc.id,
                    doc_id=doc_id,
                    page=1,
                    text="BERT paper content on page 1.",
                )
            )
            db.commit()
        return bench_pdf

    def test_all_document_endpoints_require_authentication(self) -> None:
        client, _ = self._make_client()
        pdf = _pdf_bytes(["Unauthenticated upload"])

        self.assertEqual(
            client.post("/documents", files={"file": ("unauth.pdf", pdf, "application/pdf")}).status_code,
            401,
        )
        self.assertEqual(client.get("/documents").status_code, 401)
        self.assertEqual(client.get("/documents/bert").status_code, 401)
        self.assertEqual(client.get("/documents/bert/status").status_code, 401)
        self.assertEqual(client.delete("/documents/bert").status_code, 401)

    def test_user_a_lifecycle_and_user_b_isolation_with_accurate_pagination(self) -> None:
        client, store = self._make_client()

        # Seed a legacy NULL-owner private upload (must remain hidden from all users)
        with self.SessionFactory() as db:
            db.add(
                Document(
                    user_id=None,
                    is_shared=False,
                    doc_id="legacy_private_doc",
                    title="Legacy Private Upload",
                    filename="legacy_private.pdf",
                    file_path="backend/data/uploads/legacy_private.pdf",
                    page_count=1,
                    status=STATUS_COMPLETED,
                )
            )
            db.commit()

        # User A uploads two private PDFs
        resp_a1 = client.post(
            "/documents",
            headers=self.headers_a,
            files={"file": ("notes_one.pdf", _pdf_bytes(["Alice notes 1"]), "application/pdf")},
        )
        resp_a2 = client.post(
            "/documents",
            headers=self.headers_a,
            files={"file": ("notes_two.pdf", _pdf_bytes(["Alice notes 2"]), "application/pdf")},
        )
        self.assertEqual(resp_a1.status_code, 202)
        self.assertEqual(resp_a2.status_code, 202)
        doc_a1 = resp_a1.json()["doc_id"]
        doc_a2 = resp_a2.json()["doc_id"]

        # User B uploads one private PDF
        resp_b = client.post(
            "/documents",
            headers=self.headers_b,
            files={"file": ("bob_doc.pdf", _pdf_bytes(["Bob content"]), "application/pdf")},
        )
        self.assertEqual(resp_b.status_code, 202)
        doc_b = resp_b.json()["doc_id"]

        # User A sees only their 2 docs (total & pagination computed after ownership filtering)
        list_a_p1 = client.get("/documents", headers=self.headers_a, params={"limit": 1, "offset": 0}).json()
        list_a_p2 = client.get("/documents", headers=self.headers_a, params={"limit": 1, "offset": 1}).json()
        self.assertEqual(list_a_p1["total"], 2)
        self.assertEqual(list_a_p2["total"], 2)
        self.assertEqual({list_a_p1["items"][0]["doc_id"], list_a_p2["items"][0]["doc_id"]}, {doc_a1, doc_a2})

        # User B sees only their 1 doc; cannot read, poll, or delete User A's docs or legacy doc
        list_b = client.get("/documents", headers=self.headers_b).json()
        self.assertEqual(list_b["total"], 1)
        self.assertEqual([item["doc_id"] for item in list_b["items"]], [doc_b])

        for target_id in (doc_a1, doc_a2, "legacy_private_doc"):
            self.assertEqual(client.get(f"/documents/{target_id}", headers=self.headers_b).status_code, 404)
            self.assertEqual(client.get(f"/documents/{target_id}/status", headers=self.headers_b).status_code, 404)
            self.assertEqual(client.delete(f"/documents/{target_id}", headers=self.headers_b).status_code, 404)

        # User A's DB row, chunks, Qdrant points, and PDF file remain intact
        self.assertEqual(client.get(f"/documents/{doc_a1}", headers=self.headers_a).status_code, 200)
        self.assertTrue((self.upload_dir / str(self.user_a.id) / f"{doc_a1}.pdf").is_file())
        self.assertIn(doc_a1, store.stored_by_doc)

        # User A can delete their own document cleanly
        del_a = client.delete(f"/documents/{doc_a1}", headers=self.headers_a)
        self.assertEqual(del_a.status_code, 200)
        self.assertTrue(del_a.json()["file_deleted"])
        self.assertFalse((self.upload_dir / str(self.user_a.id) / f"{doc_a1}.pdf").exists())

    def test_shared_benchmark_readable_by_all_users_and_read_only_for_ordinary_users(self) -> None:
        bench_pdf = self._seed_shared_benchmark(doc_id="bert")
        client, store = self._make_client()
        store.stored_by_doc["bert"] = [{"chunk_id": "bert_p0001_c0000_bench00000001", "doc_id": "bert", "page": 1}]

        for hdrs in (self.headers_a, self.headers_b):
            list_res = client.get("/documents", headers=hdrs)
            self.assertEqual(list_res.status_code, 200)
            self.assertEqual(list_res.json()["total"], 1)
            self.assertTrue(list_res.json()["items"][0]["is_shared"])

            detail_res = client.get("/documents/bert", headers=hdrs)
            self.assertEqual(detail_res.status_code, 200)
            self.assertTrue(detail_res.json()["is_shared"])
            self.assertNotIn("file_path", detail_res.json())

            status_res = client.get("/documents/bert/status", headers=hdrs)
            self.assertEqual(status_res.status_code, 200)
            self.assertTrue(status_res.json()["is_shared"])

            del_res = client.delete("/documents/bert", headers=hdrs)
            self.assertEqual(del_res.status_code, 403)

        # Benchmark file, DB record, chunks, and Qdrant vectors remain untouched
        self.assertTrue(bench_pdf.is_file())
        self.assertIn("bert", store.stored_by_doc)
        with self.SessionFactory() as db:
            bench_row = db.execute(select(Document).where(Document.doc_id == "bert")).scalar_one()
            self.assertTrue(bench_row.is_shared)
            self.assertEqual(len(bench_row.chunks), 1)

    def test_identical_filenames_and_benchmark_filename_do_not_collide_or_overwrite(self) -> None:
        bench_pdf = self._seed_shared_benchmark(doc_id="bert")
        original_bench_bytes = bench_pdf.read_bytes()
        client, _ = self._make_client()

        up_a = client.post(
            "/documents",
            headers=self.headers_a,
            files={"file": ("bert.pdf", _pdf_bytes(["Alice's custom bert notes"]), "application/pdf")},
            data={"doc_id": "bert", "title": "Alice Custom BERT"},
        )
        up_b = client.post(
            "/documents",
            headers=self.headers_b,
            files={"file": ("bert.pdf", _pdf_bytes(["Bob's custom bert notes"]), "application/pdf")},
            data={"doc_id": "bert", "title": "Bob Custom BERT"},
        )
        self.assertEqual(up_a.status_code, 202)
        self.assertEqual(up_b.status_code, 202)

        doc_id_a = up_a.json()["doc_id"]
        doc_id_b = up_b.json()["doc_id"]
        self.assertNotEqual(doc_id_a, "bert")
        self.assertNotEqual(doc_id_b, "bert")
        self.assertNotEqual(doc_id_a, doc_id_b)
        self.assertEqual(up_a.json()["filename"], "bert.pdf")
        self.assertEqual(up_b.json()["filename"], "bert.pdf")
        self.assertEqual(up_a.json()["title"], "Alice Custom BERT")
        self.assertEqual(up_b.json()["title"], "Bob Custom BERT")
        self.assertFalse(up_a.json()["is_shared"])
        self.assertFalse(up_b.json()["is_shared"])

        path_a = self.upload_dir / str(self.user_a.id) / f"{doc_id_a}.pdf"
        path_b = self.upload_dir / str(self.user_b.id) / f"{doc_id_b}.pdf"
        self.assertTrue(path_a.is_file())
        self.assertTrue(path_b.is_file())
        self.assertNotEqual(path_a, path_b)
        self.assertEqual(bench_pdf.read_bytes(), original_bench_bytes)

    def test_windows_backslash_path_traversal_filename_sanitized_and_bad_doc_id_rejected(self) -> None:
        self.assertEqual(_sanitize_filename(r"..\..\secrets\paper.pdf"), "paper.pdf")
        self.assertEqual(_sanitize_filename("../../secrets/paper.pdf"), "paper.pdf")
        with self.assertRaises(DocumentValidationError):
            _sanitize_filename("..\\..\\")

        client, _ = self._make_client()
        valid = _pdf_bytes(["Safe PDF payload"])

        # Windows backslash traversal in upload filename stays contained inside user directory
        resp_ok = client.post(
            "/documents",
            headers=self.headers_a,
            files={"file": (r"..\..\evil\my_paper.pdf", valid, "application/pdf")},
        )
        self.assertEqual(resp_ok.status_code, 202)
        payload = resp_ok.json()
        self.assertEqual(payload["filename"], "my_paper.pdf")
        expected = self.upload_dir / str(self.user_a.id) / f"{payload['doc_id']}.pdf"
        self.assertTrue(expected.is_file())

        # Path traversal in explicit doc_id is still rejected
        resp_bad = client.post(
            "/documents",
            headers=self.headers_a,
            files={"file": ("ok.pdf", valid, "application/pdf")},
            data={"doc_id": "..\\escape"},
        )
        self.assertEqual(resp_bad.status_code, 400)

    def test_ingestion_worker_and_pipeline_enforce_ownership_and_protect_shared_docs(self) -> None:
        # 1. Shared benchmark document & another user's private document
        bench_pdf = self._seed_shared_benchmark(doc_id="bert")
        user_a_pdf = self.upload_dir / str(self.user_a.id) / "alice_priv.pdf"
        user_a_pdf.parent.mkdir(parents=True, exist_ok=True)
        user_a_pdf.write_bytes(_pdf_bytes(["Alice private text"]))

        with self.SessionFactory() as db:
            alice_doc = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_priv",
                title="Alice Private",
                filename="alice_priv.pdf",
                file_path=str(user_a_pdf),
                page_count=1,
                status=STATUS_PENDING,
            )
            db.add(alice_doc)
            db.commit()
            db.refresh(alice_doc)
            alice_doc_uuid = alice_doc.id
            bench_row = db.execute(select(Document).where(Document.doc_id == "bert")).scalar_one()
            bench_uuid = bench_row.id

        store = _FakeVectorStore(fail_after_batches=0)

        # Mismatched owner user_id -> skipped without touching status/chunks/Qdrant
        run_document_ingestion_task(
            doc_id="alice_priv",
            expected_user_id=self.user_b.id,
            expected_document_id=alice_doc_uuid,
            pdf_path=user_a_pdf,
            title="Alice Private",
            session_factory=self.SessionFactory,
            embedder=_FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=store,  # type: ignore[arg-type]
        )
        # Mismatched document UUID -> skipped
        run_document_ingestion_task(
            doc_id="alice_priv",
            expected_user_id=self.user_a.id,
            expected_document_id=uuid.uuid4(),
            pdf_path=user_a_pdf,
            title="Alice Private",
            session_factory=self.SessionFactory,
            embedder=_FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=store,  # type: ignore[arg-type]
        )
        # Target is shared benchmark -> rejected even if UUID matches
        run_document_ingestion_task(
            doc_id="bert",
            expected_user_id=self.user_a.id,
            expected_document_id=bench_uuid,
            pdf_path=bench_pdf,
            title="BERT",
            session_factory=self.SessionFactory,
            embedder=_FakeEmbedder(),  # type: ignore[arg-type]
            vector_store=store,  # type: ignore[arg-type]
        )
        self.assertEqual(store.deleted_doc_ids, [])

        with self.SessionFactory() as db:
            refreshed_alice = db.get(Document, alice_doc_uuid)
            assert refreshed_alice is not None
            self.assertEqual(refreshed_alice.status, STATUS_PENDING)
            self.assertIsNone(refreshed_alice.error_message)

            # Pipeline refuses to promote private doc to shared=True
            with self.assertRaises(IngestionError) as ctx_promote:
                ingest_pdf(
                    pdf_path=user_a_pdf,
                    doc_id="alice_priv",
                    db_session=db,
                    embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                    vector_store=store,  # type: ignore[arg-type]
                    is_shared=True,
                )
            self.assertEqual(ctx_promote.exception.stage, "ownership_check")

            # Pipeline refuses to overwrite shared doc during private ingestion
            with self.assertRaises(IngestionError) as ctx_overwrite:
                ingest_pdf(
                    pdf_path=bench_pdf,
                    doc_id="bert",
                    db_session=db,
                    embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                    vector_store=store,  # type: ignore[arg-type]
                    is_shared=False,
                )
            self.assertEqual(ctx_overwrite.exception.stage, "ownership_check")

        # Database check constraint forbids shared document with non-null owner
        with self.SessionFactory() as db:
            db.add(
                Document(
                    user_id=self.user_a.id,
                    is_shared=True,
                    doc_id="invalid_shared_owned",
                    title="Invalid",
                    filename="invalid.pdf",
                    file_path="invalid.pdf",
                    page_count=1,
                    status=STATUS_PENDING,
                )
            )
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

    def test_failed_ingestion_cleanup_and_error_persistence_respect_ownership(self) -> None:
        user_a_pdf = self.upload_dir / str(self.user_a.id) / "alice_fail.pdf"
        user_a_pdf.parent.mkdir(parents=True, exist_ok=True)
        user_a_pdf.write_bytes(_pdf_bytes(["Alice page 1", "Alice page 2"]))

        with self.SessionFactory() as db:
            alice_doc = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_fail",
                title="Alice Fail",
                filename="alice_fail.pdf",
                file_path=str(user_a_pdf),
                page_count=2,
                status=STATUS_PENDING,
            )
            db.add(alice_doc)
            db.commit()
            db.refresh(alice_doc)
            alice_doc_uuid = alice_doc.id

        # If row ownership mutates/re-assigns mid-run before failure cleanup, cleanup must not delete
        # the mismatched document's chunks or overwrite its error_message.
        store = _FakeVectorStore(fail_after_batches=1)

        from app.services import documents as doc_svc

        orig_ingest = doc_svc.ingest_pdf

        def reassign_before_fail(*args: Any, **kwargs: Any):
            with self.SessionFactory() as other_db:
                row = other_db.get(Document, alice_doc_uuid)
                assert row is not None
                row.user_id = self.user_b.id
                row.status = STATUS_COMPLETED
                other_db.add(
                    DocumentChunk(
                        chunk_id="alice_fail_p0001_c0000_kept00000001",
                        document_id=alice_doc_uuid,
                        doc_id="alice_fail",
                        page=1,
                        text="Reassigned chunk must stay intact",
                    )
                )
                other_db.commit()
            raise IngestionError("Simulated failure after reassignment", doc_id="alice_fail", stage="qdrant_upsert")

        with patch("app.services.documents.ingest_pdf", side_effect=reassign_before_fail):
            run_document_ingestion_task(
                doc_id="alice_fail",
                expected_user_id=self.user_a.id,
                expected_document_id=alice_doc_uuid,
                pdf_path=user_a_pdf,
                title="Alice Fail",
                session_factory=self.SessionFactory,
                embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                vector_store=store,  # type: ignore[arg-type]
            )
        assert orig_ingest is not None

        with self.SessionFactory() as db:
            row = db.get(Document, alice_doc_uuid)
            assert row is not None
            self.assertEqual(row.status, STATUS_COMPLETED)
            self.assertIsNone(row.error_message)
            self.assertEqual(
                len(db.execute(select(DocumentChunk).where(DocumentChunk.document_id == alice_doc_uuid)).all()),
                1,
            )
        self.assertEqual(store.deleted_doc_ids, [])

    def test_ingest_pdf_refuses_completion_when_owner_reassigned_before_final_update(self) -> None:
        user_a_pdf = self.upload_dir / str(self.user_a.id) / "alice_race_complete.pdf"
        user_a_pdf.parent.mkdir(parents=True, exist_ok=True)
        user_a_pdf.write_bytes(_pdf_bytes(["Page 1 content for race completion test."]))

        with self.SessionFactory() as db:
            alice_doc = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_race_complete",
                title="Alice Race Complete",
                filename="alice_race_complete.pdf",
                file_path=str(user_a_pdf),
                page_count=1,
                status=STATUS_PROCESSING,
            )
            db.add(alice_doc)
            db.commit()
            db.refresh(alice_doc)
            doc_uuid = alice_doc.id

        session_factory = self.SessionFactory
        user_b_id = self.user_b.id

        class _ReassigningVectorStore(_FakeVectorStore):
            def upsert_chunks(self, chunks, embeddings, batch_size: int = 64) -> int:
                count = super().upsert_chunks(chunks, embeddings, batch_size=batch_size)
                with session_factory() as other_db:
                    reassigned = other_db.get(Document, doc_uuid)
                    assert reassigned is not None
                    reassigned.user_id = user_b_id
                    reassigned.status = STATUS_PROCESSING
                    other_db.commit()
                return count

        store = _ReassigningVectorStore()
        with self.SessionFactory() as db:
            with self.assertRaises(IngestionError) as ctx:
                ingest_pdf(
                    pdf_path=user_a_pdf,
                    doc_id="alice_race_complete",
                    db_session=db,
                    embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                    vector_store=store,  # type: ignore[arg-type]
                    title="Alice Race Complete",
                    expected_user_id=self.user_a.id,
                    expected_document_id=doc_uuid,
                    is_shared=False,
                )
        self.assertEqual(ctx.exception.stage, "ownership_check")

        with self.SessionFactory() as db:
            persisted = db.get(Document, doc_uuid)
            assert persisted is not None
            self.assertEqual(persisted.user_id, self.user_b.id)
            self.assertNotEqual(persisted.status, STATUS_COMPLETED)
            self.assertNotEqual(persisted.status, STATUS_FAILED)

    def test_ingest_pdf_conditional_completion_update_blocks_stale_select_race(self) -> None:
        user_a_pdf = self.upload_dir / str(self.user_a.id) / "alice_cond_complete.pdf"
        user_a_pdf.parent.mkdir(parents=True, exist_ok=True)
        user_a_pdf.write_bytes(_pdf_bytes(["Conditional completion race content."]))

        with self.SessionFactory() as db:
            doc = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_cond_complete",
                title="Alice Cond Complete",
                filename="alice_cond_complete.pdf",
                file_path=str(user_a_pdf),
                page_count=1,
                status=STATUS_PROCESSING,
            )
            db.add(doc)
            db.commit()
            db.refresh(doc)
            doc_uuid = doc.id

        session_factory = self.SessionFactory
        user_b_id = self.user_b.id

        class _ReassignOnQdrantStore(_FakeVectorStore):
            def upsert_chunks(self, chunks, embeddings, batch_size: int = 64) -> int:
                count = super().upsert_chunks(chunks, embeddings, batch_size=batch_size)
                with session_factory() as other_db:
                    row = other_db.get(Document, doc_uuid)
                    assert row is not None
                    row.user_id = user_b_id
                    row.status = STATUS_PENDING
                    other_db.commit()
                return count

        store = _ReassignOnQdrantStore()
        # Even if _verify_existing_document_ownership did not raise on SELECT,
        # the atomic conditional UPDATE WHERE user_id = expected_user_id must match 0 rows.
        with self.SessionFactory() as db:
            with patch("app.ingestion.pipeline._verify_existing_document_ownership", return_value=None):
                with self.assertRaises(IngestionError) as ctx:
                    ingest_pdf(
                        pdf_path=user_a_pdf,
                        doc_id="alice_cond_complete",
                        db_session=db,
                        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                        vector_store=store,  # type: ignore[arg-type]
                        title="Alice Cond Complete",
                        expected_user_id=self.user_a.id,
                        expected_document_id=doc_uuid,
                        is_shared=False,
                    )
        self.assertEqual(ctx.exception.stage, "ownership_check")

        with self.SessionFactory() as db:
            persisted = db.get(Document, doc_uuid)
            assert persisted is not None
            self.assertEqual(persisted.user_id, self.user_b.id)
            self.assertEqual(persisted.status, STATUS_PENDING)

    def test_ingest_pdf_refuses_postgres_upsert_when_owner_reassigned_mid_run(self) -> None:
        user_a_pdf = self.upload_dir / str(self.user_a.id) / "alice_race_upsert.pdf"
        user_a_pdf.parent.mkdir(parents=True, exist_ok=True)
        user_a_pdf.write_bytes(_pdf_bytes(["Alice incoming text that must not overwrite Bob."]))

        with self.SessionFactory() as db:
            alice_doc = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_race_upsert",
                title="Original Title",
                filename="alice_race_upsert.pdf",
                file_path=str(user_a_pdf),
                page_count=1,
                status=STATUS_PROCESSING,
            )
            db.add(alice_doc)
            db.commit()
            db.refresh(alice_doc)
            doc_uuid = alice_doc.id

        from app.ingestion import pipeline as pipeline_mod

        orig_chunk_pages = pipeline_mod.chunk_pages

        def chunk_and_reassign(*args: Any, **kwargs: Any):
            with self.SessionFactory() as other_db:
                row = other_db.get(Document, doc_uuid)
                assert row is not None
                row.user_id = self.user_b.id
                row.title = "Bob Intact Title"
                row.status = STATUS_COMPLETED
                other_db.add(
                    DocumentChunk(
                        chunk_id="alice_race_upsert_p0001_c0000_bobkept00001",
                        document_id=doc_uuid,
                        doc_id="alice_race_upsert",
                        page=1,
                        text="Bob kept chunk text.",
                    )
                )
                other_db.commit()
            return orig_chunk_pages(*args, **kwargs)

        store = _FakeVectorStore()
        with self.SessionFactory() as db:
            with patch("app.ingestion.pipeline.chunk_pages", side_effect=chunk_and_reassign):
                with self.assertRaises(IngestionError) as ctx:
                    ingest_pdf(
                        pdf_path=user_a_pdf,
                        doc_id="alice_race_upsert",
                        db_session=db,
                        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                        vector_store=store,  # type: ignore[arg-type]
                        title="Should Never Overwrite Title",
                        expected_user_id=self.user_a.id,
                        expected_document_id=doc_uuid,
                        is_shared=False,
                    )
        self.assertEqual(ctx.exception.stage, "ownership_check")
        self.assertEqual(store.deleted_doc_ids, [])

        with self.SessionFactory() as db:
            persisted = db.get(Document, doc_uuid)
            assert persisted is not None
            self.assertEqual(persisted.user_id, self.user_b.id)
            self.assertEqual(persisted.title, "Bob Intact Title")
            self.assertEqual(persisted.status, STATUS_COMPLETED)
            chunks = db.execute(
                select(DocumentChunk).where(DocumentChunk.document_id == doc_uuid)
            ).scalars().all()
            self.assertEqual([c.chunk_id for c in chunks], ["alice_race_upsert_p0001_c0000_bobkept00001"])

    def test_ingest_pdf_failure_update_skips_when_owner_reassigned_before_failure(self) -> None:
        user_a_pdf = self.upload_dir / str(self.user_a.id) / "alice_fail_race.pdf"
        user_a_pdf.parent.mkdir(parents=True, exist_ok=True)
        user_a_pdf.write_bytes(_pdf_bytes(["Alice failure race content."]))

        with self.SessionFactory() as db:
            alice_doc = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_fail_race",
                title="Alice Fail Race",
                filename="alice_fail_race.pdf",
                file_path=str(user_a_pdf),
                page_count=1,
                status=STATUS_PROCESSING,
            )
            db.add(alice_doc)
            db.commit()
            db.refresh(alice_doc)
            doc_uuid = alice_doc.id

        # Case 1: Reassigned between initial ownership pre-check and load_pdf failure.
        def reassign_and_fail_load(*_args: Any, **_kwargs: Any):
            with self.SessionFactory() as other_db:
                row = other_db.get(Document, doc_uuid)
                assert row is not None
                row.user_id = self.user_b.id
                row.status = STATUS_COMPLETED
                other_db.commit()
            raise RuntimeError("Simulated load failure after reassignment")

        store = _FakeVectorStore()
        with self.SessionFactory() as db:
            with patch("app.ingestion.pipeline.load_pdf", side_effect=reassign_and_fail_load):
                with self.assertRaises(IngestionError) as ctx_load:
                    ingest_pdf(
                        pdf_path=user_a_pdf,
                        doc_id="alice_fail_race",
                        db_session=db,
                        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                        vector_store=store,  # type: ignore[arg-type]
                        title="Alice Fail Race",
                        expected_user_id=self.user_a.id,
                        expected_document_id=doc_uuid,
                        is_shared=False,
                    )
        self.assertEqual(ctx_load.exception.stage, "load_pdf")

        with self.SessionFactory() as db:
            persisted = db.get(Document, doc_uuid)
            assert persisted is not None
            self.assertEqual(persisted.user_id, self.user_b.id)
            self.assertEqual(persisted.status, STATUS_COMPLETED)

        # Case 2: Reassigned after postgres upsert and right before qdrant_upsert fails.
        with self.SessionFactory() as db:
            row = db.get(Document, doc_uuid)
            assert row is not None
            row.user_id = self.user_a.id
            row.is_shared = False
            row.status = STATUS_PROCESSING
            db.commit()

        session_factory = self.SessionFactory
        user_b_id = self.user_b.id

        class _ReassignAndFailQdrantStore(_FakeVectorStore):
            def upsert_chunks(self, chunks, embeddings, batch_size: int = 64) -> int:
                with session_factory() as other_db:
                    other_row = other_db.get(Document, doc_uuid)
                    assert other_row is not None
                    other_row.user_id = user_b_id
                    other_row.status = STATUS_COMPLETED
                    other_db.commit()
                raise RuntimeError("Simulated Qdrant outage after reassignment")

        with self.SessionFactory() as db:
            with self.assertRaises(IngestionError) as ctx_qdrant:
                ingest_pdf(
                    pdf_path=user_a_pdf,
                    doc_id="alice_fail_race",
                    db_session=db,
                    embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                    vector_store=_ReassignAndFailQdrantStore(),  # type: ignore[arg-type]
                    title="Alice Fail Race",
                    expected_user_id=self.user_a.id,
                    expected_document_id=doc_uuid,
                    is_shared=False,
                )
        self.assertEqual(ctx_qdrant.exception.stage, "qdrant_upsert")

        with self.SessionFactory() as db:
            persisted = db.get(Document, doc_uuid)
            assert persisted is not None
            self.assertEqual(persisted.user_id, self.user_b.id)
            self.assertEqual(persisted.status, STATUS_COMPLETED)

    def test_mark_document_failed_uses_atomic_conditional_update_without_select(self) -> None:
        bench_pdf = self._seed_shared_benchmark(doc_id="bert")
        assert bench_pdf.exists()
        with self.SessionFactory() as db:
            alice_doc = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_atomic_fail",
                title="Alice Atomic Fail",
                filename="alice_atomic_fail.pdf",
                file_path=str(self.upload_dir / str(self.user_a.id) / "alice_atomic_fail.pdf"),
                page_count=1,
                status=STATUS_PROCESSING,
            )
            db.add(alice_doc)
            db.commit()
            db.refresh(alice_doc)
            alice_uuid = alice_doc.id
            bench_row = db.execute(select(Document).where(Document.doc_id == "bert")).scalar_one()
            bench_uuid = bench_row.id

        executed_sql: list[str] = []

        def _capture_sql(_conn, _cursor, statement, _parameters, _context, _executemany) -> None:
            executed_sql.append(statement.strip().upper())

        event.listen(self.engine, "before_cursor_execute", _capture_sql)
        try:
            with self.SessionFactory() as db:
                # Wrong owner / wrong UUID / wrong shared state -> 0 rows updated, returns False
                self.assertFalse(
                    _mark_document_failed(
                        db,
                        "alice_atomic_fail",
                        expected_user_id=self.user_b.id,
                        expected_document_id=alice_uuid,
                        is_shared=False,
                    )
                )
                self.assertFalse(
                    _mark_document_failed(
                        db,
                        "alice_atomic_fail",
                        expected_user_id=self.user_a.id,
                        expected_document_id=uuid.uuid4(),
                        is_shared=False,
                    )
                )
                self.assertFalse(
                    _mark_document_failed(
                        db,
                        "bert",
                        expected_user_id=None,
                        expected_document_id=bench_uuid,
                        is_shared=False,
                    )
                )
                self.assertFalse(
                    _mark_document_failed(
                        db,
                        "bert",
                        expected_user_id=self.user_a.id,
                        expected_document_id=bench_uuid,
                        is_shared=False,
                    )
                )

                # Confirm NO SELECT statements were issued inside _mark_document_failed
                self.assertFalse(any(sql.startswith("SELECT") for sql in executed_sql))

                # Matching owner + UUID + private flag -> rowcount == 1, returns True
                self.assertTrue(
                    _mark_document_failed(
                        db,
                        "alice_atomic_fail",
                        expected_user_id=self.user_a.id,
                        expected_document_id=alice_uuid,
                        is_shared=False,
                    )
                )
                # Matching shared benchmark (user_id=None, is_shared=True) -> rowcount == 1, returns True
                self.assertTrue(
                    _mark_document_failed(
                        db,
                        "bert",
                        expected_user_id=None,
                        expected_document_id=bench_uuid,
                        is_shared=True,
                    )
                )
        finally:
            event.remove(self.engine, "before_cursor_execute", _capture_sql)

        with self.SessionFactory() as db:
            refreshed_alice = db.get(Document, alice_uuid)
            refreshed_bench = db.get(Document, bench_uuid)
            assert refreshed_alice is not None and refreshed_bench is not None
            self.assertEqual(refreshed_alice.status, STATUS_FAILED)
            self.assertEqual(refreshed_bench.status, STATUS_FAILED)

    def test_cleanup_failed_ingestion_artifacts_blocks_mid_transaction_reassignment_race(self) -> None:
        with self.SessionFactory() as db:
            doc = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="cleanup_race_doc",
                title="Cleanup Race",
                filename="cleanup_race.pdf",
                file_path=str(self.upload_dir / str(self.user_a.id) / "cleanup_race_doc.pdf"),
                page_count=1,
                status=STATUS_PROCESSING,
            )
            db.add(doc)
            db.flush()
            db.add(
                DocumentChunk(
                    chunk_id="cleanup_race_doc_p0001_c0000_000000000001",
                    document_id=doc.id,
                    doc_id=doc.doc_id,
                    page=1,
                    text="Chunk must survive reassignment between SELECT and DELETE.",
                )
            )
            db.commit()
            doc_uuid = doc.id

        store = _FakeVectorStore()
        store.stored_by_doc["cleanup_race_doc"] = [
            {"chunk_id": "cleanup_race_doc_p0001_c0000_000000000001", "doc_id": "cleanup_race_doc", "page": 1}
        ]

        reassigned = {"done": False}
        session_factory = self.SessionFactory
        user_b_id = self.user_b.id

        def _reassign_right_before_chunk_delete(_conn, _cursor, statement, _params, _context, _execmany) -> None:
            sql = statement.strip().upper()
            if not reassigned["done"] and sql.startswith("DELETE FROM DOCUMENT_CHUNKS"):
                reassigned["done"] = True
                with session_factory() as other_db:
                    other_row = other_db.get(Document, doc_uuid)
                    assert other_row is not None
                    other_row.user_id = user_b_id
                    other_row.status = STATUS_COMPLETED
                    other_db.commit()

        event.listen(self.engine, "before_cursor_execute", _reassign_right_before_chunk_delete)
        try:
            with self.SessionFactory() as db:
                warnings = _cleanup_failed_ingestion_artifacts(
                    db,
                    doc_id="cleanup_race_doc",
                    expected_user_id=self.user_a.id,
                    expected_document_id=doc_uuid,
                    vector_store=store,  # type: ignore[arg-type]
                )
        finally:
            event.remove(self.engine, "before_cursor_execute", _reassign_right_before_chunk_delete)

        self.assertEqual(warnings, [])
        self.assertTrue(reassigned["done"])
        # Reassigned document's Qdrant vectors and PostgreSQL chunk MUST remain untouched!
        self.assertEqual(store.deleted_doc_ids, [])
        self.assertIn("cleanup_race_doc", store.stored_by_doc)
        with self.SessionFactory() as db:
            persisted = db.get(Document, doc_uuid)
            assert persisted is not None
            self.assertEqual(persisted.user_id, self.user_b.id)
            self.assertEqual(persisted.status, STATUS_COMPLETED)
            chunks = db.execute(
                select(DocumentChunk).where(DocumentChunk.document_id == doc_uuid)
            ).scalars().all()
            self.assertEqual(len(chunks), 1)

    def test_persist_document_failure_uses_atomic_conditional_update_without_select(self) -> None:
        with self.SessionFactory() as db:
            doc = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="persist_fail_race",
                title="Persist Fail Race",
                filename="persist_fail_race.pdf",
                file_path=str(self.upload_dir / str(self.user_a.id) / "persist_fail_race.pdf"),
                page_count=1,
                status=STATUS_PROCESSING,
                error_message="original error",
            )
            db.add(doc)
            db.commit()
            doc_uuid = doc.id

        executed_sql: list[str] = []

        def _capture_sql(_conn, _cursor, statement, _params, _context, _execmany) -> None:
            executed_sql.append(statement.strip().upper())

        event.listen(self.engine, "before_cursor_execute", _capture_sql)
        try:
            with self.SessionFactory() as db:
                # Wrong owner -> skipped without SELECT or modifying row
                _persist_document_failure(
                    db,
                    "persist_fail_race",
                    "Should not overwrite",
                    expected_user_id=self.user_b.id,
                    expected_document_id=doc_uuid,
                )
                # Wrong document UUID -> skipped
                _persist_document_failure(
                    db,
                    "persist_fail_race",
                    "Should not overwrite",
                    expected_user_id=self.user_a.id,
                    expected_document_id=uuid.uuid4(),
                )
                self.assertFalse(any(sql.startswith("SELECT") for sql in executed_sql))

            with self.SessionFactory() as db:
                row = db.get(Document, doc_uuid)
                assert row is not None
                self.assertEqual(row.status, STATUS_PROCESSING)
                self.assertEqual(row.error_message, "original error")

                # Reassigned to is_shared=True -> rejected atomically
                row.user_id = None  # type: ignore[assignment]
                row.is_shared = True
                db.commit()

            with self.SessionFactory() as db:
                _persist_document_failure(
                    db,
                    "persist_fail_race",
                    "Must not touch shared doc",
                    expected_user_id=self.user_a.id,
                    expected_document_id=doc_uuid,
                )
                row = db.get(Document, doc_uuid)
                assert row is not None
                self.assertEqual(row.status, STATUS_PROCESSING)
                self.assertEqual(row.error_message, "original error")

                # Restore private owner -> atomic conditional update succeeds and redacts secrets
                row.is_shared = False
                row.user_id = self.user_a.id
                db.commit()

            with self.SessionFactory() as db:
                _persist_document_failure(
                    db,
                    "persist_fail_race",
                    "Failure with AIzaSecretKey1234567890",
                    expected_user_id=self.user_a.id,
                    expected_document_id=doc_uuid,
                )
        finally:
            event.remove(self.engine, "before_cursor_execute", _capture_sql)

        with self.SessionFactory() as db:
            final_row = db.get(Document, doc_uuid)
            assert final_row is not None
            self.assertEqual(final_row.status, STATUS_FAILED)
            self.assertIn("[REDACTED]", final_row.error_message or "")
            self.assertNotIn("AIzaSecretKey1234567890", final_row.error_message or "")

    def test_run_document_ingestion_task_final_completion_update_skips_reassigned_document(self) -> None:
        user_a_pdf = self.upload_dir / str(self.user_a.id) / "alice_final_race.pdf"
        user_a_pdf.parent.mkdir(parents=True, exist_ok=True)
        user_a_pdf.write_bytes(_pdf_bytes(["Content for final completion race test."]))

        with self.SessionFactory() as db:
            doc = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_final_race",
                title="Alice Final Race",
                filename="alice_final_race.pdf",
                file_path=str(user_a_pdf),
                page_count=1,
                status=STATUS_PENDING,
            )
            db.add(doc)
            db.commit()
            doc_uuid = doc.id

        session_factory = self.SessionFactory
        user_b_id = self.user_b.id

        def _ingest_then_reassign(*_args: Any, **_kwargs: Any):
            with session_factory() as other_db:
                row = other_db.get(Document, doc_uuid)
                assert row is not None
                row.user_id = user_b_id
                row.status = STATUS_FAILED
                row.error_message = "Bob note must remain intact"
                other_db.commit()
            return None

        store = _FakeVectorStore()
        with patch("app.services.documents.ingest_pdf", side_effect=_ingest_then_reassign):
            run_document_ingestion_task(
                doc_id="alice_final_race",
                expected_user_id=self.user_a.id,
                expected_document_id=doc_uuid,
                pdf_path=user_a_pdf,
                title="Alice Final Race",
                session_factory=self.SessionFactory,
                embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                vector_store=store,  # type: ignore[arg-type]
            )

        with self.SessionFactory() as db:
            persisted = db.get(Document, doc_uuid)
            assert persisted is not None
            self.assertEqual(persisted.user_id, self.user_b.id)
            self.assertEqual(persisted.status, STATUS_FAILED)
            self.assertEqual(persisted.error_message, "Bob note must remain intact")

            # Case 2: Reassigned AFTER SELECT ... FOR UPDATE and right BEFORE final conditional UPDATE.
            persisted.user_id = self.user_a.id
            persisted.is_shared = False
            persisted.status = STATUS_PENDING
            persisted.error_message = None
            db.commit()

        mid_update_reassigned = {"done": False}

        def _reassign_right_before_final_update(_conn, _cursor, statement, parameters, _context, _execmany) -> None:
            sql = statement.strip().upper()
            param_vals = parameters.values() if isinstance(parameters, dict) else parameters
            if (
                not mid_update_reassigned["done"]
                and sql.startswith("UPDATE DOCUMENTS")
                and param_vals is not None
                and STATUS_COMPLETED in param_vals
            ):
                mid_update_reassigned["done"] = True
                with session_factory() as other_db:
                    other_row = other_db.get(Document, doc_uuid)
                    assert other_row is not None
                    other_row.user_id = user_b_id
                    other_row.status = STATUS_PENDING
                    other_row.error_message = "Mid-update reassigned"
                    other_db.commit()

        event.listen(self.engine, "before_cursor_execute", _reassign_right_before_final_update)
        try:
            with patch("app.services.documents.ingest_pdf", return_value=None):
                run_document_ingestion_task(
                    doc_id="alice_final_race",
                    expected_user_id=self.user_a.id,
                    expected_document_id=doc_uuid,
                    pdf_path=user_a_pdf,
                    title="Alice Final Race",
                    session_factory=self.SessionFactory,
                    embedder=_FakeEmbedder(),  # type: ignore[arg-type]
                    vector_store=store,  # type: ignore[arg-type]
                )
        finally:
            event.remove(self.engine, "before_cursor_execute", _reassign_right_before_final_update)

        self.assertTrue(mid_update_reassigned["done"])
        with self.SessionFactory() as db:
            persisted = db.get(Document, doc_uuid)
            assert persisted is not None
            self.assertEqual(persisted.user_id, self.user_b.id)
            self.assertEqual(persisted.status, STATUS_PENDING)
            self.assertEqual(persisted.error_message, "Mid-update reassigned")

    def test_delete_document_and_data_blocks_reassignment_race_and_enforces_lock_invariants(self) -> None:
        bench_pdf = self._seed_shared_benchmark(doc_id="bert")
        user_a_pdf = self.upload_dir / str(self.user_a.id) / "alice_del_race.pdf"
        user_a_pdf.parent.mkdir(parents=True, exist_ok=True)
        user_a_pdf.write_bytes(_pdf_bytes(["Alice PDF bytes that must survive reassignment race."]))

        proc_pdf = self.upload_dir / str(self.user_a.id) / "alice_del_proc.pdf"
        proc_pdf.write_bytes(_pdf_bytes(["Alice processing PDF."]))

        with self.SessionFactory() as db:
            alice_doc = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_del_race",
                title="Alice Delete Race",
                filename="alice_del_race.pdf",
                file_path=str(user_a_pdf),
                page_count=1,
                status=STATUS_COMPLETED,
            )
            proc_doc = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_del_proc",
                title="Alice Processing",
                filename="alice_del_proc.pdf",
                file_path=str(proc_pdf),
                page_count=1,
                status=STATUS_PROCESSING,
            )
            db.add_all([alice_doc, proc_doc])
            db.flush()
            db.add(
                DocumentChunk(
                    chunk_id="alice_del_race_p0001_c0000_000000000001",
                    document_id=alice_doc.id,
                    doc_id=alice_doc.doc_id,
                    page=1,
                    text="Chunk belonging to reassigned document.",
                )
            )
            db.commit()
            alice_uuid = alice_doc.id
            proc_uuid = proc_doc.id

        store = _FakeVectorStore()
        store.stored_by_doc["alice_del_race"] = [
            {"chunk_id": "alice_del_race_p0001_c0000_000000000001", "doc_id": "alice_del_race", "page": 1}
        ]
        store.stored_by_doc["bert"] = [
            {"chunk_id": "bert_p0001_c0000_bench00000001", "doc_id": "bert", "page": 1}
        ]

        with self.SessionFactory() as db:
            # 1. Shared benchmark -> DocumentForbiddenError (vectors, DB, file intact)
            with self.assertRaises(DocumentForbiddenError):
                delete_document_and_data(
                    db,
                    doc_id="bert",
                    user_id=self.user_a.id,
                    vector_store=store,  # type: ignore[arg-type]
                    upload_dir=self.upload_dir,
                )
            self.assertTrue(bench_pdf.is_file())
            self.assertIn("bert", store.stored_by_doc)

            # 2. Processing document -> DocumentConflictError (vectors, DB, file intact)
            with self.assertRaises(DocumentConflictError):
                delete_document_and_data(
                    db,
                    doc_id="alice_del_proc",
                    user_id=self.user_a.id,
                    vector_store=store,  # type: ignore[arg-type]
                    upload_dir=self.upload_dir,
                    expected_document_id=proc_uuid,
                )
            self.assertTrue(proc_pdf.is_file())

            # 3. Mismatched expected_document_id -> DocumentNotFoundError
            with self.assertRaises(DocumentNotFoundError):
                delete_document_and_data(
                    db,
                    doc_id="alice_del_race",
                    user_id=self.user_a.id,
                    vector_store=store,  # type: ignore[arg-type]
                    upload_dir=self.upload_dir,
                    expected_document_id=uuid.uuid4(),
                )
            self.assertEqual(store.deleted_doc_ids, [])

        # 4. Ownership reassignment between initial SELECT ... FOR UPDATE and conditional DELETE
        reassigned = {"done": False}
        session_factory = self.SessionFactory
        user_b_id = self.user_b.id

        def _reassign_before_delete(_conn, _cursor, statement, _params, _context, _execmany) -> None:
            sql = statement.strip().upper()
            if not reassigned["done"] and sql.startswith("DELETE FROM DOCUMENTS"):
                reassigned["done"] = True
                with session_factory() as other_db:
                    other_row = other_db.get(Document, alice_uuid)
                    assert other_row is not None
                    other_row.user_id = user_b_id
                    other_db.commit()

        event.listen(self.engine, "before_cursor_execute", _reassign_before_delete)
        try:
            with self.SessionFactory() as db:
                with self.assertRaises(DocumentNotFoundError):
                    delete_document_and_data(
                        db,
                        doc_id="alice_del_race",
                        user_id=self.user_a.id,
                        vector_store=store,  # type: ignore[arg-type]
                        upload_dir=self.upload_dir,
                        expected_document_id=alice_uuid,
                    )
        finally:
            event.remove(self.engine, "before_cursor_execute", _reassign_before_delete)

        self.assertTrue(reassigned["done"])
        # Another user's Qdrant vectors, DB row, chunks, and PDF file survive the race!
        self.assertEqual(store.deleted_doc_ids, [])
        self.assertIn("alice_del_race", store.stored_by_doc)
        self.assertTrue(user_a_pdf.is_file())
        with self.SessionFactory() as db:
            persisted = db.get(Document, alice_uuid)
            assert persisted is not None
            self.assertEqual(persisted.user_id, self.user_b.id)
            chunks = db.execute(
                select(DocumentChunk).where(DocumentChunk.document_id == alice_uuid)
            ).scalars().all()
            self.assertEqual(len(chunks), 1)

            # Restore ownership to User A to verify explicit zero-row DELETE rollback path
            persisted.user_id = self.user_a.id
            db.commit()

        # 5. Conditional DELETE affecting 0 rows rolls back and skips Qdrant & disk unlink
        with self.SessionFactory() as db:
            orig_execute = db.execute
            rollback_spy: list[bool] = []
            orig_rollback = db.rollback

            def wrapped_rollback() -> None:
                rollback_spy.append(True)
                orig_rollback()

            class _ZeroRowResult:
                rowcount = 0

            def wrapped_execute(stmt: Any, *args: Any, **kwargs: Any) -> Any:
                if "DELETE FROM documents" in str(stmt):
                    return _ZeroRowResult()
                return orig_execute(stmt, *args, **kwargs)

            db.rollback = wrapped_rollback  # type: ignore[method-assign]
            db.execute = wrapped_execute  # type: ignore[method-assign]
            with self.assertRaises(DocumentNotFoundError):
                delete_document_and_data(
                    db,
                    doc_id="alice_del_race",
                    user_id=self.user_a.id,
                    vector_store=store,  # type: ignore[arg-type]
                    upload_dir=self.upload_dir,
                    expected_document_id=alice_uuid,
                )
            self.assertTrue(rollback_spy)
            self.assertEqual(store.deleted_doc_ids, [])
            self.assertTrue(user_a_pdf.is_file())

        # 6. Normal verified delete succeeds cleanly and removes Qdrant vectors, DB row, and PDF
        with self.SessionFactory() as db:
            summary = delete_document_and_data(
                db,
                doc_id="alice_del_race",
                user_id=self.user_a.id,
                vector_store=store,  # type: ignore[arg-type]
                upload_dir=self.upload_dir,
                expected_document_id=alice_uuid,
            )
        self.assertTrue(summary["deleted"])
        self.assertEqual(summary["chunks_deleted"], 1)
        self.assertTrue(summary["file_deleted"])
        self.assertFalse(user_a_pdf.exists())
        self.assertNotIn("alice_del_race", store.stored_by_doc)
        with self.SessionFactory() as db:
            self.assertIsNone(db.get(Document, alice_uuid))
            self.assertEqual(
                db.execute(
                    select(DocumentChunk).where(DocumentChunk.document_id == alice_uuid)
                ).all(),
                [],
            )


class TestDocumentOwnershipMigration(unittest.TestCase):
    """Verify migration 0391d5f854d9 benchmark backfill, legacy upload isolation, and downgrade."""

    def test_migration_backfills_only_verified_benchmark_docs_and_downgrades_cleanly(self) -> None:
        alembic_ini = BACKEND_DIR / "alembic.ini"
        cfg = Config(str(alembic_ini))
        script_dir = ScriptDirectory.from_config(cfg)

        rev = script_dir.get_revision("0391d5f854d9")
        self.assertIsNotNone(rev)
        self.assertEqual(rev.down_revision, "c03b8e2d403b")

        with tempfile.TemporaryDirectory() as tmp_dir:
            sqlite_path = Path(tmp_dir) / "stage10_3_migration.db"
            db_cfg = Config(str(alembic_ini))
            db_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{sqlite_path}")

            alembic_command.upgrade(db_cfg, "c03b8e2d403b")
            eng = create_db_engine(f"sqlite:///{sqlite_path}")
            try:
                now_ts = datetime.now(timezone.utc).isoformat()
                owner_id = uuid.uuid4().hex
                with eng.begin() as conn:
                    conn.execute(
                        text(
                            "INSERT INTO users (id, email, password_hash, is_active, role, token_version, created_at) "
                            "VALUES (:id, :email, :pw, 1, 'user', 0, :created_at)"
                        ),
                        {
                            "id": owner_id,
                            "email": "mig-owner@retrieveiq.local",
                            "pw": "!disabled!",
                            "created_at": now_ts,
                        },
                    )
                    # 1. Verified benchmark doc (POSIX path under data/papers/) -> is_shared=True
                    # 2. Verified benchmark doc (Windows path under data\papers\) -> is_shared=True
                    # 3. NULL-owner doc with benchmark doc_id BUT under uploads/ -> stays is_shared=False
                    # 4. NULL-owner legacy upload doc under uploads/ -> stays is_shared=False
                    # 5. NULL-owner unverified doc_id under data/papers/ -> stays is_shared=False
                    # 6. User-owned doc -> stays is_shared=False
                    rows = [
                        (uuid.uuid4().hex, None, "bert", "BERT", "bert.pdf", "backend/data/papers/bert.pdf"),
                        (uuid.uuid4().hex, None, "lora", "LoRA", "lora.pdf", r"C:\repo\backend\data\papers\lora.pdf"),
                        (uuid.uuid4().hex, None, "gpt3", "Fake GPT3 Upload", "gpt3.pdf", "backend/data/uploads/gpt3.pdf"),
                        (uuid.uuid4().hex, None, "legacy_upload", "Legacy Upload", "legacy.pdf", "backend/data/uploads/legacy.pdf"),
                        (uuid.uuid4().hex, None, "unknown_paper", "Unknown Paper", "unknown.pdf", "backend/data/papers/unknown.pdf"),
                        (uuid.uuid4().hex, owner_id, "user_paper", "User Paper", "user.pdf", "backend/data/uploads/user.pdf"),
                    ]
                    for doc_uuid, uid, doc_id, title, fname, fpath in rows:
                        conn.execute(
                            text(
                                "INSERT INTO documents (id, user_id, doc_id, title, filename, file_path, page_count, status, created_at) "
                                "VALUES (:id, :uid, :doc_id, :title, :fname, :fpath, 5, 'completed', :ts)"
                            ),
                            {
                                "id": doc_uuid,
                                "uid": uid,
                                "doc_id": doc_id,
                                "title": title,
                                "fname": fname,
                                "fpath": fpath,
                                "ts": now_ts,
                            },
                        )

                alembic_command.upgrade(db_cfg, "0391d5f854d9")

                doc_cols = {c["name"]: c for c in inspect(eng).get_columns("documents")}
                self.assertIn("is_shared", doc_cols)
                self.assertFalse(doc_cols["is_shared"]["nullable"])

                with eng.connect() as conn:
                    by_doc_id = {
                        row["doc_id"]: bool(row["is_shared"])
                        for row in conn.execute(
                            text("SELECT doc_id, is_shared FROM documents")
                        ).mappings()
                    }
                    self.assertEqual(
                        by_doc_id,
                        {
                            "bert": True,
                            "lora": True,
                            "gpt3": False,
                            "legacy_upload": False,
                            "unknown_paper": False,
                            "user_paper": False,
                        },
                    )

                alembic_command.downgrade(db_cfg, "c03b8e2d403b")
                reverted_cols = {c["name"] for c in inspect(eng).get_columns("documents")}
                self.assertNotIn("is_shared", reverted_cols)
                with eng.connect() as conn:
                    count = conn.execute(text("SELECT COUNT(*) FROM documents")).scalar_one()
                    self.assertEqual(count, 6)
            finally:
                eng.dispose()


if __name__ == "__main__":
    unittest.main()
