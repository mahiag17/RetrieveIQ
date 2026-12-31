"""End-to-end PDF ingestion pipeline connecting Phase 2 and Phase 3 components."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentChunk
from app.ingestion.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkContent,
    chunk_pages,
)
from app.ingestion.cleaner import clean_document_pages
from app.ingestion.pdf_loader import load_pdf
from app.retrieval.embedder import EmbeddingGenerator
from app.retrieval.vector_store import DEFAULT_UPSERT_BATCH_SIZE, QdrantVectorStore

STATUS_PENDING = "pending"
STATUS_PROCESSING = "processing"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

DEFAULT_BENCHMARK_PATH = Path(__file__).resolve().parents[2] / "data" / "benchmark.json"


class IngestionError(RuntimeError):
    """Raised when ingesting a PDF fails at any pipeline stage."""

    def __init__(self, message: str, *, doc_id: str, stage: str) -> None:
        super().__init__(message)
        self.doc_id = doc_id
        self.stage = stage


@dataclass(frozen=True)
class IngestionResult:
    """Per-document summary returned by ``ingest_pdf``."""

    doc_id: str
    filename: str
    status: str
    pages_extracted: int = 0
    chunks_created: int = 0
    embeddings_generated: int = 0
    vectors_upserted: int = 0
    error: str | None = None


@dataclass
class IngestionSummary:
    """Aggregate summary across a batch ingestion run."""

    total_pdfs: int = 0
    succeeded: int = 0
    failed: int = 0
    total_pages: int = 0
    total_chunks: int = 0
    total_embeddings: int = 0
    total_vectors: int = 0
    results: list[IngestionResult] = field(default_factory=list)

    def record(self, result: IngestionResult) -> None:
        """Accumulate a single document result into the summary."""
        self.total_pdfs += 1
        self.total_pages += result.pages_extracted
        self.total_chunks += result.chunks_created
        self.total_embeddings += result.embeddings_generated
        self.total_vectors += result.vectors_upserted
        if result.status == STATUS_COMPLETED:
            self.succeeded += 1
        else:
            self.failed += 1
        self.results.append(result)


def load_benchmark_metadata(
    benchmark_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load document metadata keyed by PDF filename from ``benchmark.json``."""
    path = DEFAULT_BENCHMARK_PATH if benchmark_path is None else Path(benchmark_path)
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    mapping: dict[str, dict[str, Any]] = {}
    for entry in data.get("documents", []):
        filename = entry.get("filename")
        if isinstance(filename, str) and filename.strip():
            mapping[filename.strip()] = entry
    return mapping


def _mark_document_failed(
    db_session: Session,
    doc_id: str,
    *,
    expected_user_id: uuid.UUID | None = None,
    expected_document_id: uuid.UUID | None = None,
    is_shared: bool | None = None,
) -> bool:
    """Atomically mark an existing document ``failed`` only if ownership and sharing still match."""
    try:
        db_session.rollback()
        db_session.expire_all()
        if expected_user_id is not None and is_shared is True:
            return False

        where_clauses: list[Any] = [Document.doc_id == doc_id]
        if expected_document_id is not None:
            where_clauses.append(Document.id == expected_document_id)

        if expected_user_id is not None:
            where_clauses.append(Document.user_id == expected_user_id)
            where_clauses.append(Document.is_shared.is_(False))
        else:
            where_clauses.append(Document.user_id.is_(None))
            if is_shared is not None:
                where_clauses.append(Document.is_shared.is_(is_shared))
            else:
                where_clauses.append(Document.is_shared.is_(False))

        result = db_session.execute(
            update(Document)
            .where(*where_clauses)
            .values(status=STATUS_FAILED)
        )
        if result.rowcount != 1:
            db_session.rollback()
            return False
        db_session.commit()
        return True
    except Exception:
        try:
            db_session.rollback()
        except Exception:
            pass
        return False


class _OwnershipCheckError(ValueError):
    """Internal error signaling an ownership, UUID, or sharing invariant violation."""


def _verify_existing_document_ownership(
    document: Document | None,
    *,
    doc_id: str,
    expected_user_id: uuid.UUID | None,
    expected_document_id: uuid.UUID | None,
    is_shared: bool | None,
) -> None:
    """Validate ownership and sharing invariants before mutating a Document row."""
    if document is None:
        if expected_user_id is not None or expected_document_id is not None:
            raise _OwnershipCheckError(
                f"Target document '{doc_id}' no longer exists for owner ingestion."
            )
        return

    if expected_document_id is not None and document.id != expected_document_id:
        raise _OwnershipCheckError(
            f"Document UUID mismatch for doc_id '{doc_id}'."
        )
    if expected_user_id is not None and (
        document.user_id != expected_user_id or document.is_shared
    ):
        raise _OwnershipCheckError(
            f"Ownership mismatch for doc_id '{doc_id}'."
        )

    if is_shared is True and document.user_id is not None:
        raise _OwnershipCheckError(
            f"Refusing to convert user-owned document '{doc_id}' into a shared benchmark document."
        )
    if is_shared is False and document.is_shared:
        raise _OwnershipCheckError(
            f"Refusing to overwrite shared benchmark document '{doc_id}' during private ingestion."
        )


def _ownership_where_clauses(
    *,
    doc_id: str,
    document: Document,
    expected_user_id: uuid.UUID | None,
    expected_document_id: uuid.UUID | None,
    is_shared: bool | None,
    require_final_shared_state: bool = False,
) -> list[Any]:
    """Build atomic SQL WHERE predicates matching verified document ownership."""
    clauses: list[Any] = [
        Document.id == document.id,
        Document.doc_id == doc_id,
    ]
    if expected_document_id is not None:
        clauses.append(Document.id == expected_document_id)

    if expected_user_id is not None:
        clauses.append(Document.user_id == expected_user_id)
        clauses.append(Document.is_shared.is_(False))
    elif document.user_id is None:
        clauses.append(Document.user_id.is_(None))
    else:
        clauses.append(Document.user_id == document.user_id)

    if is_shared is False:
        clauses.append(Document.is_shared.is_(False))
    elif is_shared is True:
        clauses.append(Document.user_id.is_(None))
        if require_final_shared_state:
            clauses.append(Document.is_shared.is_(True))
        else:
            clauses.append(Document.is_shared.is_(document.is_shared))
    else:
        clauses.append(Document.is_shared.is_(document.is_shared))

    return clauses


def _upsert_document_and_chunks(
    db_session: Session,
    *,
    doc_id: str,
    title: str,
    filename: str,
    file_path: str,
    page_count: int,
    chunks: list[ChunkContent],
    expected_user_id: uuid.UUID | None = None,
    expected_document_id: uuid.UUID | None = None,
    is_shared: bool | None = None,
) -> Document:
    """Persist or update a Document and its DocumentChunks atomically within one transaction."""
    db_session.expire_all()
    document = db_session.execute(
        select(Document)
        .where(Document.doc_id == doc_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).scalar_one_or_none()

    _verify_existing_document_ownership(
        document,
        doc_id=doc_id,
        expected_user_id=expected_user_id,
        expected_document_id=expected_document_id,
        is_shared=is_shared,
    )

    if document is None:
        document = Document(
            user_id=None,
            is_shared=bool(is_shared) if is_shared is not None else False,
            doc_id=doc_id,
            title=title,
            filename=filename,
            file_path=file_path,
            page_count=page_count,
            status=STATUS_PROCESSING,
        )
        db_session.add(document)
        db_session.flush()
    else:
        update_values: dict[str, Any] = {
            "title": title,
            "filename": filename,
            "file_path": file_path,
            "page_count": page_count,
            "status": STATUS_PROCESSING,
        }
        if is_shared is not None and document.user_id is None:
            update_values["is_shared"] = is_shared

        update_where = _ownership_where_clauses(
            doc_id=doc_id,
            document=document,
            expected_user_id=expected_user_id,
            expected_document_id=expected_document_id,
            is_shared=is_shared,
            require_final_shared_state=False,
        )
        update_result = db_session.execute(
            update(Document)
            .where(*update_where)
            .values(**update_values)
        )
        if update_result.rowcount != 1:
            raise _OwnershipCheckError(
                f"Concurrent ownership or sharing change detected during upsert for doc_id '{doc_id}'."
            )
        db_session.refresh(document)

    existing_chunks = {
        row.chunk_id: row
        for row in db_session.execute(
            select(DocumentChunk).where(DocumentChunk.document_id == document.id)
        ).scalars()
    }
    incoming_ids = {chunk["chunk_id"] for chunk in chunks}

    for stale_id, stale_row in existing_chunks.items():
        if stale_id not in incoming_ids:
            db_session.delete(stale_row)

    for chunk in chunks:
        existing_row = existing_chunks.get(chunk["chunk_id"])
        if existing_row is not None:
            existing_row.doc_id = chunk["doc_id"]
            existing_row.page = chunk["page"]
            existing_row.text = chunk["text"]
        else:
            db_session.add(
                DocumentChunk(
                    chunk_id=chunk["chunk_id"],
                    document_id=document.id,
                    doc_id=chunk["doc_id"],
                    page=chunk["page"],
                    text=chunk["text"],
                )
            )

    db_session.commit()
    return document


def _normalize_file_path(pdf_path: Path) -> str:
    """Return a stable POSIX-style file path relative to repo root when possible."""
    resolved = pdf_path.resolve()
    repo_root = Path(__file__).resolve().parents[3]
    try:
        return resolved.relative_to(repo_root).as_posix()
    except ValueError:
        return str(resolved)


def ingest_pdf(
    pdf_path: str | Path,
    doc_id: str,
    db_session: Session,
    embedder: EmbeddingGenerator,
    vector_store: QdrantVectorStore,
    *,
    title: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_batch_size: int | None = None,
    upsert_batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    remove_headers_footers: bool = True,
    expected_user_id: uuid.UUID | None = None,
    expected_document_id: uuid.UUID | None = None,
    is_shared: bool | None = None,
) -> IngestionResult:
    """Ingest a single PDF through extract → clean → chunk → Postgres → embed → Qdrant.

    Marks the PostgreSQL ``Document`` record as ``completed`` only after both
    PostgreSQL and Qdrant operations succeed. Any failure marks an existing
    document record as ``failed`` and raises ``IngestionError``.
    """
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string.")

    clean_doc_id = doc_id.strip()
    path = Path(pdf_path)
    filename = path.name
    display_title = title.strip() if isinstance(title, str) and title.strip() else path.stem
    stored_path = _normalize_file_path(path)

    failure_user_id: uuid.UUID | None = expected_user_id
    failure_document_id: uuid.UUID | None = expected_document_id
    failure_is_shared: bool | None = (
        False if expected_user_id is not None else is_shared
    )

    # Pre-check ownership/sharing invariants before extracting or modifying Qdrant.
    if expected_user_id is not None or expected_document_id is not None or is_shared is not None:
        started_outside_tx = not db_session.in_transaction()
        try:
            existing_doc = db_session.execute(
                select(Document)
                .where(Document.doc_id == clean_doc_id)
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            _verify_existing_document_ownership(
                existing_doc,
                doc_id=clean_doc_id,
                expected_user_id=expected_user_id,
                expected_document_id=expected_document_id,
                is_shared=is_shared,
            )
            if existing_doc is not None:
                if failure_document_id is None:
                    failure_document_id = existing_doc.id
                if failure_user_id is None:
                    failure_user_id = existing_doc.user_id
                failure_is_shared = bool(existing_doc.is_shared)
        except Exception as exc:
            if started_outside_tx:
                try:
                    db_session.rollback()
                except Exception:
                    pass
            raise IngestionError(
                f"Ownership check failed for doc_id '{clean_doc_id}': {exc}",
                doc_id=clean_doc_id,
                stage="ownership_check",
            ) from exc
        if started_outside_tx:
            db_session.rollback()

    # 1. Extract pages
    try:
        pages = load_pdf(path, clean_doc_id)
    except Exception as exc:
        _mark_document_failed(
            db_session,
            clean_doc_id,
            expected_user_id=failure_user_id,
            expected_document_id=failure_document_id,
            is_shared=failure_is_shared,
        )
        raise IngestionError(
            f"Failed to load PDF '{path}' for doc_id '{clean_doc_id}': {exc}",
            doc_id=clean_doc_id,
            stage="load_pdf",
        ) from exc

    page_count = len(pages)

    # 2. Clean pages (and strip NUL 0x00 bytes disallowed by PostgreSQL text columns)
    try:
        cleaned_pages = clean_document_pages(
            pages,
            remove_headers_footers=remove_headers_footers,
        )
        for page_entry in cleaned_pages:
            if "\x00" in page_entry["text"]:
                page_entry["text"] = page_entry["text"].replace("\x00", "")
    except Exception as exc:
        _mark_document_failed(
            db_session,
            clean_doc_id,
            expected_user_id=failure_user_id,
            expected_document_id=failure_document_id,
            is_shared=failure_is_shared,
        )
        raise IngestionError(
            f"Failed to clean pages for doc_id '{clean_doc_id}': {exc}",
            doc_id=clean_doc_id,
            stage="clean_pages",
        ) from exc

    # 3. Chunk pages (clean=False avoids redundant per-page cleaning)
    try:
        chunks = chunk_pages(
            cleaned_pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            clean=False,
        )
        if not chunks:
            raise ValueError("Chunking produced zero non-empty chunks.")
    except Exception as exc:
        _mark_document_failed(
            db_session,
            clean_doc_id,
            expected_user_id=failure_user_id,
            expected_document_id=failure_document_id,
            is_shared=failure_is_shared,
        )
        raise IngestionError(
            f"Failed to chunk pages for doc_id '{clean_doc_id}': {exc}",
            doc_id=clean_doc_id,
            stage="chunk_pages",
        ) from exc

    # 4. Persist document (status='processing') and chunks in PostgreSQL
    try:
        document = _upsert_document_and_chunks(
            db_session,
            doc_id=clean_doc_id,
            title=display_title,
            filename=filename,
            file_path=stored_path,
            page_count=page_count,
            chunks=chunks,
            expected_user_id=expected_user_id,
            expected_document_id=expected_document_id,
            is_shared=is_shared,
        )
    except _OwnershipCheckError as exc:
        try:
            db_session.rollback()
        except Exception:
            pass
        raise IngestionError(
            f"Ownership check failed for doc_id '{clean_doc_id}': {exc}",
            doc_id=clean_doc_id,
            stage="ownership_check",
        ) from exc
    except Exception as exc:
        _mark_document_failed(
            db_session,
            clean_doc_id,
            expected_user_id=failure_user_id,
            expected_document_id=failure_document_id,
            is_shared=failure_is_shared,
        )
        raise IngestionError(
            f"Failed to persist PostgreSQL records for doc_id '{clean_doc_id}': {exc}",
            doc_id=clean_doc_id,
            stage="postgres_upsert",
        ) from exc

    if failure_document_id is None:
        failure_document_id = document.id
    if failure_user_id is None:
        failure_user_id = document.user_id
    failure_is_shared = bool(document.is_shared)

    # 5. Ensure Qdrant collection, remove stale vectors for doc_id, embed & upsert in batches
    embeddings_generated = 0
    vectors_upserted = 0
    batch_size = embedding_batch_size or embedder.batch_size
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        _mark_document_failed(
            db_session,
            clean_doc_id,
            expected_user_id=failure_user_id,
            expected_document_id=failure_document_id,
            is_shared=failure_is_shared,
        )
        raise IngestionError(
            f"Invalid embedding batch size {batch_size!r} for doc_id '{clean_doc_id}'.",
            doc_id=clean_doc_id,
            stage="embed_and_upsert",
        )

    try:
        vector_store.ensure_collection()
        vector_store.delete_by_doc_id(clean_doc_id)

        payload_user_id = str(document.user_id) if document.user_id is not None else None
        payload_is_shared = bool(document.is_shared)

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_vectors = embedder.embed_documents([c["text"] for c in batch_chunks])
            embeddings_generated += int(batch_vectors.shape[0])
            payload_chunks = [
                {
                    **chunk,
                    "user_id": payload_user_id,
                    "is_shared": payload_is_shared,
                }
                for chunk in batch_chunks
            ]
            vectors_upserted += vector_store.upsert_chunks(
                payload_chunks,
                batch_vectors,
                batch_size=upsert_batch_size,
            )
    except Exception as exc:
        _mark_document_failed(
            db_session,
            clean_doc_id,
            expected_user_id=failure_user_id,
            expected_document_id=failure_document_id,
            is_shared=failure_is_shared,
        )
        raise IngestionError(
            f"Failed during Qdrant embedding/upsert for doc_id '{clean_doc_id}': {exc}",
            doc_id=clean_doc_id,
            stage="qdrant_upsert",
        ) from exc

    # 6. Atomically re-verify ownership and mark document completed only after Qdrant succeeds
    try:
        db_session.expire_all()
        latest_document = db_session.execute(
            select(Document)
            .where(Document.doc_id == clean_doc_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).scalar_one_or_none()
        if latest_document is None:
            raise _OwnershipCheckError(
                f"Target document '{clean_doc_id}' no longer exists before completion."
            )
        _verify_existing_document_ownership(
            latest_document,
            doc_id=clean_doc_id,
            expected_user_id=expected_user_id,
            expected_document_id=expected_document_id,
            is_shared=is_shared,
        )
        completion_where = _ownership_where_clauses(
            doc_id=clean_doc_id,
            document=latest_document,
            expected_user_id=expected_user_id,
            expected_document_id=expected_document_id,
            is_shared=is_shared,
            require_final_shared_state=True,
        )
        completion_result = db_session.execute(
            update(Document)
            .where(*completion_where)
            .values(status=STATUS_COMPLETED)
        )
        if completion_result.rowcount != 1:
            raise _OwnershipCheckError(
                f"Concurrent ownership or sharing change detected before completion for doc_id '{clean_doc_id}'."
            )
        db_session.commit()
    except _OwnershipCheckError as exc:
        try:
            db_session.rollback()
        except Exception:
            pass
        raise IngestionError(
            f"Ownership check failed for doc_id '{clean_doc_id}': {exc}",
            doc_id=clean_doc_id,
            stage="ownership_check",
        ) from exc
    except Exception as exc:
        _mark_document_failed(
            db_session,
            clean_doc_id,
            expected_user_id=failure_user_id,
            expected_document_id=failure_document_id,
            is_shared=failure_is_shared,
        )
        raise IngestionError(
            f"Failed to finalize document status for doc_id '{clean_doc_id}': {exc}",
            doc_id=clean_doc_id,
            stage="finalize_status",
        ) from exc

    return IngestionResult(
        doc_id=clean_doc_id,
        filename=filename,
        status=STATUS_COMPLETED,
        pages_extracted=page_count,
        chunks_created=len(chunks),
        embeddings_generated=embeddings_generated,
        vectors_upserted=vectors_upserted,
    )
