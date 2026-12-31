"""API tests for RetrieveIQ's Phase 8 Document Management endpoints."""

from __future__ import annotations

import secrets
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pymupdf
from fastapi.testclient import TestClient
from sqlalchemy import event, select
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
from app.main import create_app  # noqa: E402
from app.retrieval.vector_store import VectorStoreError  # noqa: E402


def _build_pdf_bytes(
    pages_text: list[str],
    *,
    encrypt_password: str | None = None,
) -> bytes:
    doc = pymupdf.open()
    try:
        for text in pages_text:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        if encrypt_password:
            return doc.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_128,
                owner_pw=encrypt_password,
                user_pw=encrypt_password,
            )
        return doc.tobytes()
    finally:
        doc.close()


class _FakeEmbedder:
    batch_size = 8

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 384), dtype=np.float32)


class _FakeVectorStore:
    def __init__(
        self,
        *,
        fail_upsert: bool = False,
        fail_delete: bool = False,
    ) -> None:
        self.fail_upsert = fail_upsert
        self.fail_delete = fail_delete
        self.ensured = False
        self.deleted_doc_ids: list[str] = []
        self.stored_by_doc: dict[str, list[dict[str, Any]]] = {}

    def ensure_collection(self) -> bool:
        self.ensured = True
        return True

    def delete_by_doc_id(self, doc_id: str) -> None:
        self.deleted_doc_ids.append(doc_id)
        if self.fail_delete:
            raise VectorStoreError("Qdrant delete failed.")
        self.stored_by_doc.pop(doc_id, None)

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: Any,
        batch_size: int = 64,
    ) -> int:
        if self.fail_upsert:
            raise VectorStoreError("Qdrant upsert failed.")
        for chunk in chunks:
            self.stored_by_doc.setdefault(chunk["doc_id"], []).append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "page": chunk["page"],
                }
            )
        return len(chunks)


class TestDocumentsAPI(unittest.TestCase):
    """Verify upload, validation, status polling, listing, detail, and delete endpoints."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.db_path = self.tmp_path / "test_documents.db"
        self.upload_dir = self.tmp_path / "uploads"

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
        self.jwt_secret = secrets.token_urlsafe(48)
        self.settings = Settings(
            _env_file=None,
            app_env="test",
            jwt_secret_key=self.jwt_secret,
            upload_dir=str(self.upload_dir),
            max_upload_size_bytes=512 * 1024,
        )
        with self.SessionFactory() as db:
            self.user = User(
                email="docs-owner@retrieveiq.local",
                password_hash=hash_password("StrongPass123!"),
                is_active=True,
                role="user",
                token_version=0,
            )
            db.add(self.user)
            db.commit()
            db.refresh(self.user)
        token, _ = create_access_token(
            user_id=self.user.id,
            token_version=self.user.token_version,
            settings=self.settings,
        )
        self.auth_headers = {"Authorization": f"Bearer {token}"}

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _make_client(
        self,
        *,
        embedder: Any | None = None,
        vector_store: Any | None = None,
        settings: Settings | None = None,
    ) -> tuple[TestClient, _FakeVectorStore]:
        active_store = vector_store or _FakeVectorStore()
        active_embedder = embedder or _FakeEmbedder()
        active_settings = settings or self.settings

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
        app.dependency_overrides[get_embedder] = lambda: active_embedder
        app.dependency_overrides[get_vector_store] = lambda: active_store
        app.dependency_overrides[get_settings] = lambda: active_settings
        return TestClient(app), active_store

    def test_upload_list_detail_status_and_delete_lifecycle(self) -> None:
        client, store = self._make_client()
        pdf_bytes = _build_pdf_bytes(
            [
                "Page one explains sparse and dense retrieval fusion.",
                "Page two explains cross-encoder reranking and citations.",
            ]
        )

        # Verify immediate 202 payload returns pending status, unique doc_id, and actual page_count=2.
        resp = client.post(
            "/documents",
            headers=self.auth_headers,
            files={"file": ("Attention Paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "Attention Test Paper"},
        )
        self.assertEqual(resp.status_code, 202)
        up = resp.json()
        doc_id = up["doc_id"]
        self.assertTrue(doc_id.startswith("attention_paper_"))
        self.assertEqual(up["title"], "Attention Test Paper")
        self.assertEqual(up["filename"], "Attention Paper.pdf")
        self.assertEqual(up["page_count"], 2)
        self.assertEqual(up["status"], "pending")
        self.assertFalse(up["is_shared"])

        # BackgroundTasks runs before TestClient returns; verify persisted completed state.
        status_resp = client.get(f"/documents/{doc_id}/status", headers=self.auth_headers)
        self.assertEqual(status_resp.status_code, 200)
        st = status_resp.json()
        self.assertEqual(st["status"], "completed")
        self.assertFalse(st["is_shared"])
        self.assertEqual(st["page_count"], 2)
        self.assertGreaterEqual(st["chunk_count"], 2)
        self.assertIsNone(st["error_message"])

        detail_resp = client.get(f"/documents/{doc_id}", headers=self.auth_headers)
        self.assertEqual(detail_resp.status_code, 200)
        detail = detail_resp.json()
        self.assertEqual(detail["doc_id"], doc_id)
        self.assertFalse(detail["is_shared"])
        self.assertNotIn("file_path", detail)
        self.assertEqual(detail["chunk_count"], st["chunk_count"])
        expected_pdf_path = self.upload_dir / str(self.user.id) / f"{doc_id}.pdf"
        self.assertTrue(expected_pdf_path.is_file())
        self.assertEqual(len(store.stored_by_doc[doc_id]), st["chunk_count"])

        # Listing with pagination and status filter
        list_resp = client.get(
            "/documents",
            headers=self.auth_headers,
            params={"limit": 10, "offset": 0, "status": "completed"},
        )
        self.assertEqual(list_resp.status_code, 200)
        listed = list_resp.json()
        self.assertEqual(listed["total"], 1)
        self.assertEqual(listed["items"][0]["doc_id"], doc_id)
        self.assertFalse(listed["items"][0]["is_shared"])
        self.assertEqual(listed["items"][0]["chunk_count"], st["chunk_count"])

        # Uploading same filename again generates a distinct doc_id without overwriting.
        second_resp = client.post(
            "/documents",
            headers=self.auth_headers,
            files={"file": ("Attention Paper.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(second_resp.status_code, 202)
        second_doc_id = second_resp.json()["doc_id"]
        self.assertNotEqual(second_doc_id, doc_id)
        self.assertEqual(
            client.delete(f"/documents/{second_doc_id}", headers=self.auth_headers).status_code,
            200,
        )

        # Delete removes Qdrant vectors, DB row/chunks, and uploaded PDF
        del_resp = client.delete(f"/documents/{doc_id}", headers=self.auth_headers)
        self.assertEqual(del_resp.status_code, 200)
        deleted = del_resp.json()
        self.assertTrue(deleted["deleted"])
        self.assertEqual(deleted["chunks_deleted"], st["chunk_count"])
        self.assertTrue(deleted["vectors_deleted"])
        self.assertTrue(deleted["file_deleted"])
        self.assertFalse(expected_pdf_path.exists())
        self.assertNotIn(doc_id, store.stored_by_doc)

        with self.SessionFactory() as db:
            self.assertIsNone(
                db.execute(select(Document).where(Document.doc_id == doc_id)).scalar_one_or_none()
            )
            self.assertEqual(
                db.execute(select(DocumentChunk).where(DocumentChunk.doc_id == doc_id)).all(),
                [],
            )

        self.assertEqual(client.get(f"/documents/{doc_id}", headers=self.auth_headers).status_code, 404)
        self.assertEqual(client.get(f"/documents/{doc_id}/status", headers=self.auth_headers).status_code, 404)
        self.assertEqual(client.delete(f"/documents/{doc_id}", headers=self.auth_headers).status_code, 404)

    def test_upload_queues_background_task_without_running_synchronously(self) -> None:
        client, _store = self._make_client()
        pdf_bytes = _build_pdf_bytes(["Single page research paper content."])

        with patch("app.api.documents.run_document_ingestion_task") as mock_task:
            resp = client.post(
                "/documents",
                headers=self.auth_headers,
                files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
                data={"doc_id": "queued_paper"},
            )
            self.assertEqual(resp.status_code, 202)
            up = resp.json()
            self.assertTrue(up["doc_id"].startswith("queued_paper_"))
            self.assertEqual(up["status"], "pending")
            mock_task.assert_called_once()
            status_resp = client.get(f"/documents/{up['doc_id']}/status", headers=self.auth_headers)
            self.assertEqual(status_resp.status_code, 200)
            self.assertEqual(status_resp.json()["status"], "pending")

    def test_upload_validation_rejects_invalid_empty_encrypted_corrupt_and_oversized_pdfs(self) -> None:
        small_settings = Settings(
            _env_file=None,
            app_env="test",
            jwt_secret_key=self.jwt_secret,
            upload_dir=str(self.upload_dir),
            max_upload_size_bytes=4096,
        )
        client, _store = self._make_client(settings=small_settings)

        # Non-PDF extension
        r_ext = client.post(
            "/documents",
            headers=self.auth_headers,
            files={"file": ("notes.txt", b"%PDF-1.7\nhello", "application/pdf")},
        )
        self.assertEqual(r_ext.status_code, 400)

        # Unsupported content type
        r_mime = client.post(
            "/documents",
            headers=self.auth_headers,
            files={"file": ("notes.pdf", b"%PDF-1.7\nhello", "text/plain")},
        )
        self.assertEqual(r_mime.status_code, 400)

        # Empty file (0 bytes)
        r_empty = client.post(
            "/documents",
            headers=self.auth_headers,
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        self.assertEqual(r_empty.status_code, 400)

        # Spoofed extension without %PDF- magic header
        r_magic = client.post(
            "/documents",
            headers=self.auth_headers,
            files={"file": ("fake.pdf", b"NOT A REAL PDF FILE", "application/pdf")},
        )
        self.assertEqual(r_magic.status_code, 400)

        # Corrupt PDF bytes with %PDF- header
        r_corrupt = client.post(
            "/documents",
            headers=self.auth_headers,
            files={"file": ("corrupt.pdf", b"%PDF-1.7\ncorrupted-binary-stream", "application/pdf")},
        )
        self.assertEqual(r_corrupt.status_code, 400)

        # Encrypted PDF
        enc_bytes = _build_pdf_bytes(["Secret page text"], encrypt_password="pw123")
        r_enc = client.post(
            "/documents",
            headers=self.auth_headers,
            files={"file": ("encrypted.pdf", enc_bytes, "application/pdf")},
        )
        self.assertEqual(r_enc.status_code, 400)

        # Text-empty PDF (1 blank page)
        blank_bytes = _build_pdf_bytes([""])
        r_blank = client.post(
            "/documents",
            headers=self.auth_headers,
            files={"file": ("blank.pdf", blank_bytes, "application/pdf")},
        )
        self.assertEqual(r_blank.status_code, 400)

        # Invalid doc_id path traversal attempt
        valid_bytes = _build_pdf_bytes(["Valid short PDF."])
        r_bad_id = client.post(
            "/documents",
            headers=self.auth_headers,
            files={"file": ("valid.pdf", valid_bytes, "application/pdf")},
            data={"doc_id": "../escape"},
        )
        self.assertEqual(r_bad_id.status_code, 400)

        # Oversized PDF (> 4096 bytes) -> 413 Content Too Large
        big_bytes = _build_pdf_bytes(
            [f"Page {idx} unique payload token {(idx * 7919) % 100000}" for idx in range(25)]
        )
        self.assertGreater(len(big_bytes), 4096)
        r_big = client.post(
            "/documents",
            headers=self.auth_headers,
            files={"file": ("oversized.pdf", big_bytes, "application/pdf")},
        )
        self.assertEqual(r_big.status_code, 413)

        # None of those invalid uploads should leave DB rows
        self.assertEqual(client.get("/documents", headers=self.auth_headers).json()["total"], 0)

    def test_background_ingestion_failure_marks_failed_and_cleans_vectors(self) -> None:
        failing_store = _FakeVectorStore(fail_upsert=True)
        client, _ = self._make_client(vector_store=failing_store)
        pdf_bytes = _build_pdf_bytes(["Page content that fails during Qdrant upsert."])

        resp = client.post(
            "/documents",
            headers=self.auth_headers,
            files={"file": ("fail_doc.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(resp.status_code, 202)
        doc_id = resp.json()["doc_id"]

        with self.SessionFactory() as db:
            persisted = db.execute(
                select(Document).where(Document.doc_id == doc_id)
            ).scalar_one()
            self.assertEqual(persisted.status, "failed")
            self.assertIsNotNone(persisted.error_message)
            self.assertIn("qdrant", (persisted.error_message or "").lower())

        st = client.get(f"/documents/{doc_id}/status", headers=self.auth_headers).json()
        self.assertEqual(st["status"], "failed")
        self.assertEqual(st["error_message"], persisted.error_message)
        detail = client.get(f"/documents/{doc_id}", headers=self.auth_headers).json()
        self.assertEqual(detail["error_message"], persisted.error_message)
        self.assertIn(doc_id, failing_store.deleted_doc_ids)

    def test_delete_preserves_external_benchmark_files_and_handles_conflicts_and_qdrant_errors(self) -> None:
        external_pdf = self.tmp_path / "external_benchmark.pdf"
        external_pdf.write_bytes(_build_pdf_bytes(["Benchmark paper"]))

        with self.SessionFactory() as db:
            db.add_all(
                [
                    Document(
                        user_id=self.user.id,
                        is_shared=False,
                        doc_id="proc_doc",
                        title="Processing Doc",
                        filename="proc.pdf",
                        file_path=str(self.upload_dir / str(self.user.id) / "proc.pdf"),
                        page_count=3,
                        status="processing",
                    ),
                    Document(
                        user_id=None,
                        is_shared=True,
                        doc_id="bench_doc",
                        title="Benchmark Doc",
                        filename="external_benchmark.pdf",
                        file_path=str(external_pdf),
                        page_count=1,
                        status="completed",
                    ),
                    Document(
                        user_id=self.user.id,
                        is_shared=False,
                        doc_id="owned_external_ref",
                        title="Owned External Ref",
                        filename="external_benchmark.pdf",
                        file_path=str(external_pdf),
                        page_count=1,
                        status="completed",
                    ),
                ]
            )
            db.commit()

        # Processing conflict -> 409
        client, _store = self._make_client()
        self.assertEqual(client.delete("/documents/proc_doc", headers=self.auth_headers).status_code, 409)

        # Shared benchmark document is read-only -> 403 Forbidden and file preserved
        self.assertEqual(client.delete("/documents/bench_doc", headers=self.auth_headers).status_code, 403)
        self.assertTrue(external_pdf.exists())

        # Qdrant delete error on user-owned doc -> 503 and PostgreSQL row kept
        failing_del_client, _ = self._make_client(
            vector_store=_FakeVectorStore(fail_delete=True)
        )
        self.assertEqual(
            failing_del_client.delete("/documents/owned_external_ref", headers=self.auth_headers).status_code,
            503,
        )
        self.assertEqual(
            client.get("/documents/owned_external_ref", headers=self.auth_headers).status_code,
            200,
        )

        # Successful delete on user-owned doc referencing external file -> DB row deleted, external PDF untouched!
        del_resp = client.delete("/documents/owned_external_ref", headers=self.auth_headers)
        self.assertEqual(del_resp.status_code, 200)
        self.assertFalse(del_resp.json()["file_deleted"])
        self.assertTrue(external_pdf.exists())

    def test_openapi_schema_documents_all_phase8_stage2_routes_and_keeps_chat_health(self) -> None:
        client, _ = self._make_client()
        schema = client.get("/openapi.json").json()
        paths = schema["paths"]
        self.assertIn("/health", paths)
        self.assertIn("/chat", paths)
        self.assertIn("/documents", paths)
        self.assertIn("/documents/{doc_id}", paths)
        self.assertIn("/documents/{doc_id}/status", paths)


if __name__ == "__main__":
    unittest.main()
