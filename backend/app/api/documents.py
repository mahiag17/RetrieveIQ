"""Document management REST API endpoints for RetrieveIQ."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Path as ApiPath,
    Query,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.api.dependencies import (
    get_current_user,
    get_db_session_factory,
    get_embedder,
    get_vector_store,
)
from app.api.schemas import (
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentStatusResponse,
    DocumentSummaryResponse,
    DocumentUploadResponse,
    ErrorResponse,
)
from app.config import Settings, get_settings
from app.db.models import User
from app.db.session import get_db
from app.ingestion.pipeline import STATUS_PENDING
from app.retrieval.embedder import EmbeddingGenerator
from app.retrieval.vector_store import QdrantVectorStore
from app.services.documents import (
    DocumentBackendError,
    DocumentConflictError,
    DocumentForbiddenError,
    DocumentNotFoundError,
    DocumentValidationError,
    DuplicateDocumentError,
    UploadTooLargeError,
    delete_document_and_data,
    get_document_with_chunk_count,
    get_failure_reason,
    list_documents,
    prepare_and_create_pending_document,
    run_document_ingestion_task,
)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a research PDF for background ingestion",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid, empty, encrypted, or corrupt PDF upload."},
        401: {"model": ErrorResponse, "description": "Authentication required."},
        409: {"model": ErrorResponse, "description": "Document with the same doc_id already exists."},
        413: {"model": ErrorResponse, "description": "Uploaded PDF exceeds maximum configured upload size."},
        503: {"model": ErrorResponse, "description": "Database persistence failed for the pending document."},
    },
)
def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Research paper PDF file to upload."),
    doc_id: str | None = Form(
        default=None,
        description="Optional document slug prefix (unique internal doc_id generated automatically).",
    ),
    title: str | None = Form(
        default=None,
        description="Optional human-readable document title (defaults to filename stem).",
    ),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    session_factory: Callable[[], Session] = Depends(get_db_session_factory),
    embedder: EmbeddingGenerator = Depends(get_embedder),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
) -> DocumentUploadResponse:
    """Validate and store a PDF in per-user storage, persist a pending Document row, and queue ingestion."""
    try:
        document, saved_path = prepare_and_create_pending_document(
            upload_file=file,
            db=db,
            user_id=current_user.id,
            upload_dir=settings.resolved_upload_dir,
            max_upload_size_bytes=settings.max_upload_size_bytes,
            doc_id=doc_id,
            title=title,
        )
    except UploadTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except DocumentValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except DocumentBackendError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    background_tasks.add_task(
        run_document_ingestion_task,
        doc_id=document.doc_id,
        expected_user_id=current_user.id,
        expected_document_id=document.id,
        pdf_path=saved_path,
        title=document.title,
        session_factory=session_factory,
        embedder=embedder,
        vector_store=vector_store,
    )

    return DocumentUploadResponse(
        doc_id=document.doc_id,
        title=document.title,
        filename=document.filename,
        page_count=document.page_count,
        status=STATUS_PENDING,
        is_shared=bool(document.is_shared),
        message="PDF accepted and queued for background ingestion.",
        created_at=document.created_at,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List indexed and uploaded documents",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        503: {"model": ErrorResponse, "description": "Database unavailable while listing documents."},
    },
)
def get_documents(
    limit: int = Query(default=20, ge=1, le=100, description="Page size (1–100)."),
    offset: int = Query(default=0, ge=0, description="Number of documents to skip."),
    doc_status: Literal["pending", "processing", "completed", "failed"] | None = Query(
        default=None,
        alias="status",
        description="Optional processing status filter.",
    ),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    """Return a paginated list of user-owned and shared documents with chunk counts."""
    try:
        items, total = list_documents(
            db,
            user_id=current_user.id,
            limit=limit,
            offset=offset,
            status_filter=doc_status,
        )
    except DocumentBackendError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return DocumentListResponse(
        items=[DocumentSummaryResponse(**item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{doc_id}",
    response_model=DocumentDetailResponse,
    summary="Retrieve full details for a document",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        404: {"model": ErrorResponse, "description": "Document not found."},
        503: {"model": ErrorResponse, "description": "Database unavailable while fetching document."},
    },
)
def get_document(
    doc_id: str = ApiPath(..., description="Unique document identifier."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentDetailResponse:
    """Return stored metadata and chunk count for an accessible ``doc_id``."""
    try:
        document, chunk_count = get_document_with_chunk_count(
            db,
            doc_id,
            user_id=current_user.id,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except DocumentBackendError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return DocumentDetailResponse(
        doc_id=document.doc_id,
        title=document.title,
        filename=document.filename,
        page_count=document.page_count,
        status=document.status,
        is_shared=bool(document.is_shared),
        chunk_count=chunk_count,
        error_message=get_failure_reason(document),
        created_at=document.created_at,
    )


@router.get(
    "/{doc_id}/status",
    response_model=DocumentStatusResponse,
    summary="Poll background processing status for a document",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        404: {"model": ErrorResponse, "description": "Document not found."},
        503: {"model": ErrorResponse, "description": "Database unavailable while checking status."},
    },
)
def get_document_status(
    doc_id: str = ApiPath(..., description="Unique document identifier."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentStatusResponse:
    """Return current processing status, page count, and chunk count for ``doc_id``."""
    try:
        document, chunk_count = get_document_with_chunk_count(
            db,
            doc_id,
            user_id=current_user.id,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except DocumentBackendError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return DocumentStatusResponse(
        doc_id=document.doc_id,
        status=document.status,
        is_shared=bool(document.is_shared),
        page_count=document.page_count,
        chunk_count=chunk_count,
        error_message=get_failure_reason(document),
        created_at=document.created_at,
    )


@router.delete(
    "/{doc_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a document and its chunks, vectors, and uploaded file",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        403: {"model": ErrorResponse, "description": "Shared benchmark documents cannot be deleted."},
        404: {"model": ErrorResponse, "description": "Document not found."},
        409: {"model": ErrorResponse, "description": "Document is actively processing and cannot be deleted yet."},
        503: {"model": ErrorResponse, "description": "Qdrant or PostgreSQL backend failed during deletion."},
    },
)
def delete_document(
    doc_id: str = ApiPath(..., description="Unique document identifier."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
) -> DocumentDeleteResponse:
    """Delete Qdrant vectors, PostgreSQL Document/DocumentChunks, and owner PDF file."""
    try:
        result = delete_document_and_data(
            db,
            doc_id=doc_id,
            user_id=current_user.id,
            vector_store=vector_store,
            upload_dir=settings.resolved_upload_dir,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except DocumentForbiddenError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except DocumentConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except DocumentBackendError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return DocumentDeleteResponse(**result)
