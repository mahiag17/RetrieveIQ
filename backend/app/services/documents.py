"""Document management service coordinating PDF validation, ingestion, and cleanup."""

from __future__ import annotations

import gc
import logging
import re
import shutil
import tempfile
import threading
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import PROJECT_ROOT
from app.db.models import Document, DocumentChunk
from app.ingestion.pdf_loader import PDFLoadError, load_pdf
from app.ingestion.pipeline import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_PROCESSING,
    IngestionError,
    ingest_pdf,
)
from app.retrieval.embedder import EmbeddingGenerator
from app.retrieval.vector_store import QdrantVectorStore, VectorStoreError

logger = logging.getLogger(__name__)

_DOC_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_SLUG_INVALID_RE = re.compile(r"[^a-z0-9_-]+")
_ALLOWED_UPLOAD_CONTENT_TYPES = {
    "",
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
}
_READ_CHUNK_BYTES = 64 * 1024
_MAX_ERROR_MESSAGE_LENGTH = 2000
_SECRET_REDACTION_PATTERNS = (
    (re.compile(r"(AIza[0-9A-Za-z_-]{10,}|Bearer\s+[^\s)\]]+|sk-[0-9A-Za-z_-]{10,})", re.IGNORECASE), "[REDACTED]"),
    (re.compile(r"(postgres(?:ql)?://[^/\s'\"]+:[^@\s'\"]+@)", re.IGNORECASE), "postgresql://[REDACTED]@"),
)

# In-process guard preventing concurrent background ingestion tasks for the same doc_id.
_ACTIVE_INGESTIONS_LOCK = threading.Lock()
_ACTIVE_INGESTION_DOC_IDS: set[str] = set()


def _sanitize_error_message(message: str, *, max_length: int = _MAX_ERROR_MESSAGE_LENGTH) -> str:
    """Redact credentials/tokens and bound persisted failure message length."""
    cleaned = str(message).strip()
    for pattern, repl in _SECRET_REDACTION_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    if len(cleaned) > max_length:
        return cleaned[: max_length - 3] + "..."
    return cleaned or "Document ingestion failed."


def _claim_active_ingestion(doc_id: str) -> bool:
    """Reserve in-process execution slot for doc_id; return False if already active."""
    with _ACTIVE_INGESTIONS_LOCK:
        if doc_id in _ACTIVE_INGESTION_DOC_IDS:
            return False
        _ACTIVE_INGESTION_DOC_IDS.add(doc_id)
        return True


def _release_active_ingestion(doc_id: str) -> None:
    with _ACTIVE_INGESTIONS_LOCK:
        _ACTIVE_INGESTION_DOC_IDS.discard(doc_id)


class DocumentServiceError(RuntimeError):
    """Base exception for document management operations."""


class DocumentValidationError(DocumentServiceError):
    """Raised when uploaded file or parameters fail validation."""


class UploadTooLargeError(DocumentServiceError):
    """Raised when uploaded PDF exceeds max_upload_size_bytes."""


class DuplicateDocumentError(DocumentServiceError):
    """Raised when a document with the same doc_id already exists."""


class DocumentNotFoundError(DocumentServiceError):
    """Raised when the requested doc_id does not exist."""


class DocumentConflictError(DocumentServiceError):
    """Raised when an operation conflicts with current document state."""


class DocumentBackendError(DocumentServiceError):
    """Raised when Qdrant or storage infrastructure fails during cleanup."""


def get_failure_reason(document: Document) -> str | None:
    """Return persisted DB error_message for a document."""
    return document.error_message


def _cleanup_failed_ingestion_artifacts(
    session: Session,
    *,
    doc_id: str,
    vector_store: QdrantVectorStore,
) -> list[str]:
    """Remove partial PostgreSQL chunks and Qdrant vectors for a failed ingestion."""
    cleanup_warnings: list[str] = []

    try:
        session.rollback()
        session.execute(delete(DocumentChunk).where(DocumentChunk.doc_id == doc_id))
        session.commit()
    except Exception as chunk_exc:
        try:
            session.rollback()
        except Exception:
            pass
        warning = f"PostgreSQL chunk cleanup failed: {chunk_exc}"
        logger.warning("Cleanup failure for doc_id='%s': %s", doc_id, warning)
        cleanup_warnings.append(warning)

    try:
        vector_store.delete_by_doc_id(doc_id)
    except Exception as vec_exc:
        warning = f"Qdrant vector cleanup failed: {vec_exc}"
        logger.warning("Cleanup failure for doc_id='%s': %s", doc_id, warning)
        cleanup_warnings.append(warning)

    return cleanup_warnings


def _persist_document_failure(session: Session, doc_id: str, reason: str) -> None:
    """Persist FAILED status and sanitized error_message if document still exists."""
    try:
        session.rollback()
        existing = session.execute(
            select(Document).where(Document.doc_id == doc_id)
        ).scalar_one_or_none()
        if existing is not None:
            existing.status = STATUS_FAILED
            existing.error_message = _sanitize_error_message(reason)
            session.commit()
    except Exception as exc:
        logger.error("Failed to persist failure status for doc_id='%s': %s", doc_id, exc)
        try:
            session.rollback()
        except Exception:
            pass


def normalize_doc_id(raw_doc_id: str | None, filename: str) -> str:
    """Validate explicit doc_id or derive a safe slug from PDF filename."""
    if raw_doc_id is not None:
        cleaned = raw_doc_id.strip()
        if not cleaned or not _DOC_ID_PATTERN.fullmatch(cleaned):
            raise DocumentValidationError(
                "doc_id must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$."
            )
        return cleaned

    stem = Path(filename).stem.lower()
    slug = _SLUG_INVALID_RE.sub("_", stem).strip("_-")
    slug = re.sub(r"_+", "_", slug)[:128].strip("_-")
    if not slug or not _DOC_ID_PATTERN.fullmatch(slug):
        raise DocumentValidationError(
            "Could not derive a valid doc_id from filename; supply doc_id explicitly."
        )
    return slug


def _sanitize_filename(raw_filename: str | None) -> str:
    if not isinstance(raw_filename, str) or not raw_filename.strip():
        raise DocumentValidationError("Uploaded file must include a filename.")
    name = Path(raw_filename.strip()).name
    if not name.lower().endswith(".pdf"):
        raise DocumentValidationError("Only PDF files (.pdf) are supported.")
    return name


def _normalize_stored_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _resolve_stored_path(file_path: str) -> Path:
    path = Path(file_path)
    if not path.is_absolute():
        return (PROJECT_ROOT / path).resolve()
    return path.resolve()


def prepare_and_create_pending_document(
    *,
    upload_file: UploadFile,
    db: Session,
    upload_dir: Path,
    max_upload_size_bytes: int,
    doc_id: str | None = None,
    title: str | None = None,
) -> tuple[Document, Path]:
    """Validate PDF bytes, store safely, create pending Document row, return (doc, path)."""
    safe_filename = _sanitize_filename(upload_file.filename)
    content_type = (upload_file.content_type or "").strip().lower()
    if content_type not in _ALLOWED_UPLOAD_CONTENT_TYPES:
        raise DocumentValidationError(
            f"Unsupported content type '{upload_file.content_type}'. Expected application/pdf."
        )

    resolved_doc_id = normalize_doc_id(doc_id, safe_filename)
    resolved_title = (
        title.strip()
        if isinstance(title, str) and title.strip()
        else Path(safe_filename).stem
    )

    existing = db.execute(
        select(Document).where(Document.doc_id == resolved_doc_id)
    ).scalar_one_or_none()
    if existing is not None:
        raise DuplicateDocumentError(
            f"Document with doc_id '{resolved_doc_id}' already exists."
        )

    upload_dir_resolved = upload_dir.resolve()
    upload_dir_resolved.mkdir(parents=True, exist_ok=True)
    target_path = (upload_dir_resolved / f"{resolved_doc_id}.pdf").resolve()
    if target_path.parent != upload_dir_resolved:
        raise DocumentValidationError("Resolved storage path escapes upload directory.")

    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{resolved_doc_id}_", suffix=".pdf", dir=str(upload_dir_resolved))
    tmp_path = Path(tmp_name)
    try:
        total_bytes = 0
        header_buf = bytearray()
        with open(tmp_fd, "wb") as handle:
            upload_file.file.seek(0)
            while True:
                chunk = upload_file.file.read(_READ_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_upload_size_bytes:
                    raise UploadTooLargeError(
                        f"Uploaded PDF exceeds maximum allowed size of {max_upload_size_bytes} bytes."
                    )
                if len(header_buf) < 1024:
                    header_buf.extend(chunk[: 1024 - len(header_buf)])
                handle.write(chunk)

        if total_bytes == 0:
            raise DocumentValidationError("Uploaded PDF file is empty (0 bytes).")
        if b"%PDF-" not in bytes(header_buf):
            raise DocumentValidationError(
                "Uploaded file content is not a valid PDF (missing %PDF- header)."
            )

        # Reuse load_pdf for corrupt, encrypted, zero-page, and extractable-text validation
        # and to populate actual 1-based page_count before inserting pending Document.
        err_msg: str | None = None
        try:
            pages = load_pdf(tmp_path, resolved_doc_id)
        except PDFLoadError as exc:
            err_msg = str(exc)
            traceback.clear_frames(exc.__traceback__)
            del exc
        if err_msg is not None:
            gc.collect()
            raise DocumentValidationError(err_msg)

        shutil.move(str(tmp_path), str(target_path))
    except Exception:
        gc.collect()
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError as unlink_exc:
            logger.warning("Could not remove temporary upload '%s': %s", tmp_path, unlink_exc)
        raise

    document = Document(
        user_id=None,
        doc_id=resolved_doc_id,
        title=resolved_title[:512],
        filename=safe_filename[:255],
        file_path=_normalize_stored_path(target_path),
        page_count=len(pages),
        status=STATUS_PENDING,
        error_message=None,
    )
    try:
        db.add(document)
        db.commit()
        db.refresh(document)
    except IntegrityError as exc:
        db.rollback()
        try:
            target_path.unlink(missing_ok=True)
        except OSError as unlink_exc:
            logger.warning("Failed to remove partial upload '%s': %s", target_path, unlink_exc)
        raise DuplicateDocumentError(
            f"Document with doc_id '{resolved_doc_id}' already exists."
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        try:
            target_path.unlink(missing_ok=True)
        except OSError as unlink_exc:
            logger.warning("Failed to remove partial upload '%s': %s", target_path, unlink_exc)
        raise DocumentBackendError(
            f"Failed to persist pending document '{resolved_doc_id}'."
        ) from exc
    except Exception:
        db.rollback()
        try:
            target_path.unlink(missing_ok=True)
        except OSError as unlink_exc:
            logger.warning("Failed to remove partial upload '%s': %s", target_path, unlink_exc)
        raise

    return document, target_path


def run_document_ingestion_task(
    *,
    doc_id: str,
    pdf_path: Path,
    title: str,
    session_factory: Callable[[], Session],
    embedder: EmbeddingGenerator,
    vector_store: QdrantVectorStore,
) -> None:
    """Hardened background worker ingesting a PDF using an independent DB session.

    Note: Executed in FastAPI's single-process ``BackgroundTasks`` pool; tasks queued
    in memory do not survive an unexpected process restart.
    """
    if not _claim_active_ingestion(doc_id):
        logger.warning(
            "Skipping duplicate concurrent ingestion task for doc_id='%s'.",
            doc_id,
        )
        return

    session: Session | None = None
    try:
        session = session_factory()
        existing = session.execute(
            select(Document).where(Document.doc_id == doc_id)
        ).scalar_one_or_none()
        if existing is None:
            logger.info(
                "Skipping background ingestion for doc_id='%s': document was deleted before execution.",
                doc_id,
            )
            return

        if existing.status not in (STATUS_PENDING, STATUS_FAILED):
            logger.warning(
                "Skipping background ingestion for doc_id='%s': status is already '%s'.",
                doc_id,
                existing.status,
            )
            return

        # Explicit lifecycle transition: pending/failed -> processing, clearing stale errors.
        existing.status = STATUS_PROCESSING
        existing.error_message = None
        session.commit()

        ingest_pdf(
            pdf_path=pdf_path,
            doc_id=doc_id,
            db_session=session,
            embedder=embedder,
            vector_store=vector_store,
            title=title,
        )

        # Refresh final state safely without resurrecting a concurrently deleted document.
        completed_doc = session.execute(
            select(Document).where(Document.doc_id == doc_id)
        ).scalar_one_or_none()
        if completed_doc is not None:
            completed_doc.status = STATUS_COMPLETED
            completed_doc.error_message = None
            session.commit()
    except IngestionError as exc:
        logger.error(
            "Background ingestion failed for doc_id='%s' at stage='%s': %s",
            doc_id,
            exc.stage,
            exc,
        )
        assert session is not None
        cleanup_warnings = _cleanup_failed_ingestion_artifacts(
            session,
            doc_id=doc_id,
            vector_store=vector_store,
        )
        full_reason = str(exc)
        if cleanup_warnings:
            full_reason = f"{full_reason} [cleanup warnings: {'; '.join(cleanup_warnings)}]"
        _persist_document_failure(session, doc_id, full_reason)
    except Exception as exc:
        logger.exception("Unexpected background ingestion failure for doc_id='%s': %s", doc_id, exc)
        if session is not None:
            cleanup_warnings = _cleanup_failed_ingestion_artifacts(
                session,
                doc_id=doc_id,
                vector_store=vector_store,
            )
            full_reason = str(exc)
            if cleanup_warnings:
                full_reason = f"{full_reason} [cleanup warnings: {'; '.join(cleanup_warnings)}]"
            _persist_document_failure(session, doc_id, full_reason)
    finally:
        if session is not None:
            try:
                session.close()
            except Exception as close_exc:
                logger.warning("Failed to close background DB session for '%s': %s", doc_id, close_exc)
        _release_active_ingestion(doc_id)


def list_documents(
    db: Session,
    *,
    limit: int = 20,
    offset: int = 0,
    status_filter: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Return paginated document summaries with chunk counts and total count."""
    try:
        count_stmt = select(func.count(Document.id))
        if status_filter is not None:
            count_stmt = count_stmt.where(Document.status == status_filter)
        total = int(db.execute(count_stmt).scalar_one())

        rows_stmt = (
            select(
                Document,
                func.count(DocumentChunk.chunk_id).label("chunk_count"),
            )
            .outerjoin(DocumentChunk, Document.id == DocumentChunk.document_id)
            .group_by(Document.id)
            .order_by(Document.created_at.desc(), Document.doc_id.asc())
            .limit(limit)
            .offset(offset)
        )
        if status_filter is not None:
            rows_stmt = rows_stmt.where(Document.status == status_filter)

        items: list[dict[str, Any]] = []
        for doc, chunk_count in db.execute(rows_stmt).all():
            items.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "filename": doc.filename,
                    "page_count": doc.page_count,
                    "status": doc.status,
                    "chunk_count": int(chunk_count or 0),
                    "created_at": doc.created_at,
                }
            )
        return items, total
    except SQLAlchemyError as exc:
        raise DocumentBackendError("Failed to list documents from database.") from exc


def get_document_with_chunk_count(db: Session, doc_id: str) -> tuple[Document, int]:
    """Fetch a Document and its chunk count, raising DocumentNotFoundError if absent."""
    try:
        row = db.execute(
            select(
                Document,
                func.count(DocumentChunk.chunk_id).label("chunk_count"),
            )
            .outerjoin(DocumentChunk, Document.id == DocumentChunk.document_id)
            .where(Document.doc_id == doc_id)
            .group_by(Document.id)
        ).one_or_none()
    except SQLAlchemyError as exc:
        raise DocumentBackendError(
            f"Failed to retrieve document '{doc_id}' from database."
        ) from exc
    if row is None:
        raise DocumentNotFoundError(f"Document '{doc_id}' was not found.")
    doc, chunk_count = row
    return doc, int(chunk_count or 0)


def delete_document_and_data(
    db: Session,
    *,
    doc_id: str,
    vector_store: QdrantVectorStore,
    upload_dir: Path,
) -> dict[str, Any]:
    """Coordinated deletion across Qdrant vectors, PostgreSQL rows, and uploaded file."""
    doc, chunk_count = get_document_with_chunk_count(db, doc_id)
    if doc.status == STATUS_PROCESSING:
        raise DocumentConflictError(
            f"Document '{doc_id}' is currently processing and cannot be deleted yet."
        )

    # 1. Remove Qdrant vectors first so failures leave PostgreSQL intact for safe retry.
    try:
        vector_store.delete_by_doc_id(doc_id)
    except VectorStoreError as exc:
        raise DocumentBackendError(
            f"Failed to delete vectors for document '{doc_id}' from Qdrant."
        ) from exc

    # 2. Delete PostgreSQL document (cascades to document_chunks).
    stored_path = _resolve_stored_path(doc.file_path)
    try:
        db.delete(doc)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise DocumentBackendError(
            f"Failed to delete document '{doc_id}' from database."
        ) from exc

    # 3. Clean up uploaded PDF only inside upload_dir (preserve seeded benchmark PDFs).
    file_deleted = False
    upload_root = upload_dir.resolve()
    try:
        is_managed_upload = stored_path.is_relative_to(upload_root)
    except ValueError:
        is_managed_upload = False

    if is_managed_upload and stored_path.is_file():
        stored_path.unlink(missing_ok=True)
        file_deleted = True

    return {
        "doc_id": doc_id,
        "deleted": True,
        "chunks_deleted": chunk_count,
        "vectors_deleted": True,
        "file_deleted": file_deleted,
    }
