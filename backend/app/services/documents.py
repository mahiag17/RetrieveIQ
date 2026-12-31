"""Document management service coordinating PDF validation, ingestion, and cleanup."""

from __future__ import annotations

import gc
import logging
import re
import shutil
import tempfile
import threading
import traceback
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from sqlalchemy import delete, func, or_, select, update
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
    """Raised when the requested doc_id does not exist or is inaccessible."""


class DocumentForbiddenError(DocumentServiceError):
    """Raised when the authenticated user lacks permission for the operation."""


class DocumentConflictError(DocumentServiceError):
    """Raised when an operation conflicts with current document state."""


class DocumentBackendError(DocumentServiceError):
    """Raised when Qdrant or storage infrastructure fails during cleanup."""


def _visibility_filter(user_id: uuid.UUID):
    """SQLAlchemy filter matching documents owned by user_id or shared benchmarks."""
    return or_(Document.user_id == user_id, Document.is_shared.is_(True))


def _owner_where_clauses(
    *,
    doc_id: str,
    expected_user_id: uuid.UUID,
    expected_document_id: uuid.UUID,
) -> tuple[Any, ...]:
    """Return strict SQL predicates matching expected private owner document."""
    return (
        Document.id == expected_document_id,
        Document.doc_id == doc_id,
        Document.user_id == expected_user_id,
        Document.is_shared.is_(False),
    )


def _matches_expected_owner(
    document: Document | None,
    *,
    expected_user_id: uuid.UUID,
    expected_document_id: uuid.UUID,
) -> bool:
    """Verify document exists, matches expected UUID/owner, and is private."""
    return (
        document is not None
        and document.id == expected_document_id
        and document.user_id == expected_user_id
        and not document.is_shared
    )


def get_failure_reason(document: Document) -> str | None:
    """Return persisted DB error_message for a document."""
    return document.error_message


def _cleanup_failed_ingestion_artifacts(
    session: Session,
    *,
    doc_id: str,
    expected_user_id: uuid.UUID,
    expected_document_id: uuid.UUID,
    vector_store: QdrantVectorStore,
) -> list[str]:
    """Remove partial PostgreSQL chunks and Qdrant vectors for a failed owner ingestion."""
    cleanup_warnings: list[str] = []
    owner_clauses = _owner_where_clauses(
        doc_id=doc_id,
        expected_user_id=expected_user_id,
        expected_document_id=expected_document_id,
    )
    ownership_verified = False

    try:
        session.rollback()
        session.expire_all()
        locked_doc_id = session.execute(
            select(Document.id)
            .where(*owner_clauses)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).scalar_one_or_none()
        if locked_doc_id is None:
            session.rollback()
            logger.warning(
                "Skipping failed-ingestion cleanup for doc_id='%s': ownership or UUID mismatch.",
                doc_id,
            )
            return cleanup_warnings

        ownership_verified = True
        owned_doc_subquery = select(Document.id).where(*owner_clauses)
        session.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == expected_document_id,
                DocumentChunk.doc_id == doc_id,
                DocumentChunk.document_id.in_(owned_doc_subquery),
            )
        )
        if session.execute(select(Document.id).where(*owner_clauses)).scalar_one_or_none() is None:
            session.rollback()
            logger.warning(
                "Skipping failed-ingestion cleanup for doc_id='%s': concurrent ownership change.",
                doc_id,
            )
            return cleanup_warnings
        session.commit()
    except Exception as chunk_exc:
        try:
            session.rollback()
        except Exception:
            pass
        warning = f"PostgreSQL chunk cleanup failed: {chunk_exc}"
        logger.warning("Cleanup failure for doc_id='%s': %s", doc_id, warning)
        cleanup_warnings.append(warning)

    if ownership_verified:
        try:
            vector_store.delete_by_doc_id(doc_id)
        except Exception as vec_exc:
            warning = f"Qdrant vector cleanup failed: {vec_exc}"
            logger.warning("Cleanup failure for doc_id='%s': %s", doc_id, warning)
            cleanup_warnings.append(warning)

    return cleanup_warnings


def _persist_document_failure(
    session: Session,
    doc_id: str,
    reason: str,
    *,
    expected_user_id: uuid.UUID,
    expected_document_id: uuid.UUID,
) -> None:
    """Atomically persist FAILED status and sanitized error_message for the verified owner doc."""
    try:
        session.rollback()
        session.expire_all()
        result = session.execute(
            update(Document)
            .where(
                *_owner_where_clauses(
                    doc_id=doc_id,
                    expected_user_id=expected_user_id,
                    expected_document_id=expected_document_id,
                )
            )
            .values(
                status=STATUS_FAILED,
                error_message=_sanitize_error_message(reason),
            )
        )
        if result.rowcount != 1:
            session.rollback()
            logger.warning(
                "Skipping failure persistence for doc_id='%s': ownership or UUID mismatch.",
                doc_id,
            )
            return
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


def build_unique_upload_doc_id(raw_doc_id: str | None, filename: str) -> str:
    """Derive a globally unique internal doc_id from a sanitized slug + random suffix."""
    base_slug = normalize_doc_id(raw_doc_id, filename)
    suffix = uuid.uuid4().hex[:8]
    # Keep total length <= 128 chars (suffix + underscore = 9 chars).
    prefix = base_slug[:119].rstrip("_-") or base_slug[:1]
    candidate = f"{prefix}_{suffix}"
    if not _DOC_ID_PATTERN.fullmatch(candidate):
        raise DocumentValidationError("Could not build a valid unique doc_id for upload.")
    return candidate


def _sanitize_filename(raw_filename: str | None) -> str:
    if not isinstance(raw_filename, str) or not raw_filename.strip():
        raise DocumentValidationError("Uploaded file must include a filename.")
    # Split on both '/' and '\' so Windows-style paths are stripped on POSIX hosts too.
    leaf = re.split(r"[\\/]", raw_filename.strip())[-1]
    name = Path(leaf).name
    if not name or name in {".", ".."} or not name.lower().endswith(".pdf"):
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
    user_id: uuid.UUID,
    upload_dir: Path,
    max_upload_size_bytes: int,
    doc_id: str | None = None,
    title: str | None = None,
) -> tuple[Document, Path]:
    """Validate PDF bytes, store in per-user dir, create pending Document row."""
    if not isinstance(user_id, uuid.UUID):
        raise DocumentValidationError("Authenticated user_id must be a valid UUID.")

    safe_filename = _sanitize_filename(upload_file.filename)
    content_type = (upload_file.content_type or "").strip().lower()
    if content_type not in _ALLOWED_UPLOAD_CONTENT_TYPES:
        raise DocumentValidationError(
            f"Unsupported content type '{upload_file.content_type}'. Expected application/pdf."
        )

    resolved_doc_id = build_unique_upload_doc_id(doc_id, safe_filename)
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
    user_upload_dir = (upload_dir_resolved / str(user_id)).resolve()
    if user_upload_dir.parent != upload_dir_resolved or not user_upload_dir.is_relative_to(upload_dir_resolved):
        raise DocumentValidationError("Resolved user upload directory escapes upload root.")
    user_upload_dir.mkdir(parents=True, exist_ok=True)

    target_path = (user_upload_dir / f"{resolved_doc_id}.pdf").resolve()
    if target_path.parent != user_upload_dir:
        raise DocumentValidationError("Resolved storage path escapes user upload directory.")

    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{resolved_doc_id}_", suffix=".pdf", dir=str(user_upload_dir))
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
        user_id=user_id,
        is_shared=False,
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
    expected_user_id: uuid.UUID,
    expected_document_id: uuid.UUID,
    pdf_path: Path,
    title: str,
    session_factory: Callable[[], Session],
    embedder: EmbeddingGenerator,
    vector_store: QdrantVectorStore,
) -> None:
    """Hardened background worker ingesting a user-owned PDF using an independent DB session.

    Verifies document UUID, owner user_id, and is_shared=False before processing,
    cleaning up artifacts, or persisting errors.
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
        owner_clauses = _owner_where_clauses(
            doc_id=doc_id,
            expected_user_id=expected_user_id,
            expected_document_id=expected_document_id,
        )
        existing = session.execute(
            select(Document)
            .where(Document.doc_id == doc_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).scalar_one_or_none()
        if existing is None:
            session.rollback()
            logger.info(
                "Skipping background ingestion for doc_id='%s': document was deleted before execution.",
                doc_id,
            )
            return

        if not _matches_expected_owner(
            existing,
            expected_user_id=expected_user_id,
            expected_document_id=expected_document_id,
        ):
            session.rollback()
            logger.warning(
                "Skipping background ingestion for doc_id='%s': ownership or sharing verification failed.",
                doc_id,
            )
            return

        if existing.status not in (STATUS_PENDING, STATUS_FAILED):
            session.rollback()
            logger.warning(
                "Skipping background ingestion for doc_id='%s': status is already '%s'.",
                doc_id,
                existing.status,
            )
            return

        # Explicit lifecycle transition: pending/failed -> processing, clearing stale errors atomically.
        start_result = session.execute(
            update(Document)
            .where(
                *owner_clauses,
                Document.status.in_((STATUS_PENDING, STATUS_FAILED)),
            )
            .values(
                status=STATUS_PROCESSING,
                error_message=None,
            )
        )
        if start_result.rowcount != 1:
            session.rollback()
            logger.warning(
                "Skipping background ingestion for doc_id='%s': concurrent ownership or status change.",
                doc_id,
            )
            return
        session.commit()

        ingest_pdf(
            pdf_path=pdf_path,
            doc_id=doc_id,
            db_session=session,
            embedder=embedder,
            vector_store=vector_store,
            title=title,
            expected_user_id=expected_user_id,
            expected_document_id=expected_document_id,
            is_shared=False,
        )

        # Atomically re-verify ownership with row lock and finalize completed status/error_message.
        session.expire_all()
        locked_completed_id = session.execute(
            select(Document.id)
            .where(*owner_clauses)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).scalar_one_or_none()
        if locked_completed_id is None:
            session.rollback()
            logger.warning(
                "Skipping final completion update for doc_id='%s': ownership or UUID mismatch.",
                doc_id,
            )
            return
        complete_result = session.execute(
            update(Document)
            .where(*owner_clauses)
            .values(
                status=STATUS_COMPLETED,
                error_message=None,
            )
        )
        if complete_result.rowcount != 1:
            session.rollback()
            logger.warning(
                "Skipping final completion update for doc_id='%s': concurrent ownership change.",
                doc_id,
            )
            return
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
            expected_user_id=expected_user_id,
            expected_document_id=expected_document_id,
            vector_store=vector_store,
        )
        full_reason = str(exc)
        if cleanup_warnings:
            full_reason = f"{full_reason} [cleanup warnings: {'; '.join(cleanup_warnings)}]"
        _persist_document_failure(
            session,
            doc_id,
            full_reason,
            expected_user_id=expected_user_id,
            expected_document_id=expected_document_id,
        )
    except Exception as exc:
        logger.exception("Unexpected background ingestion failure for doc_id='%s': %s", doc_id, exc)
        if session is not None:
            cleanup_warnings = _cleanup_failed_ingestion_artifacts(
                session,
                doc_id=doc_id,
                expected_user_id=expected_user_id,
                expected_document_id=expected_document_id,
                vector_store=vector_store,
            )
            full_reason = str(exc)
            if cleanup_warnings:
                full_reason = f"{full_reason} [cleanup warnings: {'; '.join(cleanup_warnings)}]"
            _persist_document_failure(
                session,
                doc_id,
                full_reason,
                expected_user_id=expected_user_id,
                expected_document_id=expected_document_id,
            )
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
    user_id: uuid.UUID,
    limit: int = 20,
    offset: int = 0,
    status_filter: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Return paginated accessible documents (owned or shared) with chunk counts and total."""
    try:
        visibility = _visibility_filter(user_id)
        count_stmt = select(func.count(Document.id)).where(visibility)
        if status_filter is not None:
            count_stmt = count_stmt.where(Document.status == status_filter)
        total = int(db.execute(count_stmt).scalar_one())

        rows_stmt = (
            select(
                Document,
                func.count(DocumentChunk.chunk_id).label("chunk_count"),
            )
            .outerjoin(DocumentChunk, Document.id == DocumentChunk.document_id)
            .where(visibility)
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
                    "is_shared": bool(doc.is_shared),
                    "chunk_count": int(chunk_count or 0),
                    "created_at": doc.created_at,
                }
            )
        return items, total
    except SQLAlchemyError as exc:
        raise DocumentBackendError("Failed to list documents from database.") from exc


def get_document_with_chunk_count(
    db: Session,
    doc_id: str,
    *,
    user_id: uuid.UUID,
) -> tuple[Document, int]:
    """Fetch an accessible Document (owned or shared) and its chunk count."""
    try:
        row = db.execute(
            select(
                Document,
                func.count(DocumentChunk.chunk_id).label("chunk_count"),
            )
            .outerjoin(DocumentChunk, Document.id == DocumentChunk.document_id)
            .where(Document.doc_id == doc_id, _visibility_filter(user_id))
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
    user_id: uuid.UUID,
    vector_store: QdrantVectorStore,
    upload_dir: Path,
    expected_document_id: uuid.UUID | None = None,
) -> dict[str, Any]:
    """Coordinated deletion for a user-owned private document across Qdrant, DB, and disk."""
    try:
        if not db.in_transaction():
            db.begin()
        db.expire_all()
        locked_doc = db.execute(
            select(Document)
            .where(Document.doc_id == doc_id, _visibility_filter(user_id))
            .with_for_update()
            .execution_options(populate_existing=True)
        ).scalar_one_or_none()
    except SQLAlchemyError as exc:
        try:
            db.rollback()
        except Exception:
            pass
        raise DocumentBackendError(
            f"Failed to retrieve document '{doc_id}' from database."
        ) from exc

    if locked_doc is None:
        db.rollback()
        raise DocumentNotFoundError(f"Document '{doc_id}' was not found.")
    if locked_doc.is_shared:
        db.rollback()
        raise DocumentForbiddenError(
            f"Document '{doc_id}' is a shared benchmark document and cannot be deleted."
        )
    if locked_doc.user_id != user_id:
        db.rollback()
        raise DocumentNotFoundError(f"Document '{doc_id}' was not found.")
    if expected_document_id is not None and locked_doc.id != expected_document_id:
        db.rollback()
        raise DocumentNotFoundError(f"Document '{doc_id}' was not found.")
    if locked_doc.status == STATUS_PROCESSING:
        db.rollback()
        raise DocumentConflictError(
            f"Document '{doc_id}' is currently processing and cannot be deleted yet."
        )

    target_document_id = locked_doc.id
    stored_path = _resolve_stored_path(locked_doc.file_path)
    owner_clauses = _owner_where_clauses(
        doc_id=doc_id,
        expected_user_id=user_id,
        expected_document_id=target_document_id,
    )

    try:
        chunk_count = int(
            db.execute(
                select(func.count(DocumentChunk.chunk_id)).where(
                    DocumentChunk.document_id == target_document_id,
                    DocumentChunk.doc_id == doc_id,
                )
            ).scalar_one()
        )
        delete_result = db.execute(
            delete(Document).where(
                *owner_clauses,
                Document.status != STATUS_PROCESSING,
            )
        )
        if delete_result.rowcount != 1:
            db.rollback()
            raise DocumentNotFoundError(f"Document '{doc_id}' was not found.")
    except DocumentNotFoundError:
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        raise DocumentBackendError(
            f"Failed to delete document '{doc_id}' from database."
        ) from exc

    # Remove Qdrant vectors while holding the DB lock (before commit) so ownership
    # cannot flip concurrently and any Qdrant failure cleanly rolls back DB deletion.
    try:
        vector_store.delete_by_doc_id(doc_id)
    except VectorStoreError as exc:
        db.rollback()
        raise DocumentBackendError(
            f"Failed to delete vectors for document '{doc_id}' from Qdrant."
        ) from exc
    except Exception:
        db.rollback()
        raise

    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise DocumentBackendError(
            f"Failed to delete document '{doc_id}' from database."
        ) from exc

    # Clean up uploaded PDF only inside the owner's upload directory after commit succeeds.
    file_deleted = False
    user_upload_root = (upload_dir.resolve() / str(user_id)).resolve()
    try:
        is_owned_upload = (
            user_upload_root.is_relative_to(upload_dir.resolve())
            and stored_path.is_relative_to(user_upload_root)
        )
    except ValueError:
        is_owned_upload = False

    if is_owned_upload and stored_path.is_file():
        stored_path.unlink(missing_ok=True)
        file_deleted = True

    return {
        "doc_id": doc_id,
        "deleted": True,
        "chunks_deleted": chunk_count,
        "vectors_deleted": True,
        "file_deleted": file_deleted,
    }
