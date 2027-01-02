"""Balanced multi-document retrieval orchestrator enforcing strict tenant isolation."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any, TypedDict

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Document
from app.ingestion.pipeline import STATUS_COMPLETED
from app.retrieval.dense import RetrievedPassage
from app.retrieval.dispatcher import (
    RetrievalDispatcher,
    RetrievalDispatcherError,
    RetrievalMethod,
    UnknownRetrievalMethodError,
)
from app.retrieval.tenant import (
    MAX_SELECTED_DOC_IDS,
    MissingTenantContextError,
    document_access_filter,
    normalize_doc_ids_filter,
    parse_tenant_user_id,
)

DEFAULT_MULTI_DOC_METHOD = RetrievalMethod.HYBRID_RERANK
DEFAULT_TOP_K_PER_DOC = 4
MIN_MULTI_DOC_SELECTION = 2
MIN_CANDIDATE_K = 1
MAX_CANDIDATE_K = 50
MIN_TOTAL_PASSAGES = 2
MAX_TOTAL_PASSAGES = 25


class MultiDocRetrievalError(RuntimeError):
    """Base error raised for balanced multi-document retrieval failures."""


class InvalidDocumentSelectionError(MultiDocRetrievalError, ValueError):
    """Raised when multi-document selection parameters are malformed or invalid."""


class MultiDocNotFoundError(MultiDocRetrievalError):
    """Raised generically when any requested document is missing, unauthorized, or not ready."""


class ValidatedDocumentMetadata(TypedDict):
    """Safe metadata for a validated, completed, accessible document."""

    doc_id: str
    title: str
    page_count: int
    is_shared: bool


class BalancedPassage(TypedDict):
    """Retrieved passage preserving full provenance and verbatim chunk excerpt."""

    chunk_id: str
    doc_id: str
    document_title: str
    page: int
    text: str
    excerpt: str
    score: float
    doc_rank: int


class MultiDocRetrievalResult(TypedDict):
    """Structured output returned by ``retrieve_balanced_by_documents``."""

    selected_doc_ids: list[str]
    documents: list[ValidatedDocumentMetadata]
    passages: list[BalancedPassage]
    passages_by_doc: dict[str, list[BalancedPassage]]
    per_doc_counts: dict[str, int]


def _validate_positive_bounded_int(
    value: Any,
    name: str,
    *,
    min_value: int = 1,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InvalidDocumentSelectionError(
            f"{name} must be a positive integer, got {value!r}."
        )
    if value < min_value:
        raise InvalidDocumentSelectionError(
            f"{name} ({value}) must be at least {min_value}."
        )
    if max_value is not None and value > max_value:
        raise InvalidDocumentSelectionError(
            f"{name} ({value}) cannot exceed configured maximum ({max_value})."
        )
    return value


def validate_accessible_documents(
    db_session: Session,
    *,
    user_id: uuid.UUID | str | None,
    doc_ids: Sequence[str] | None,
    min_docs: int = MIN_MULTI_DOC_SELECTION,
    max_docs: int = MAX_SELECTED_DOC_IDS,
) -> list[ValidatedDocumentMetadata]:
    """Validate that all requested ``doc_ids`` exist, are completed, and are accessible.

    Uses a single generic ``MultiDocNotFoundError`` for missing, unauthorized,
    legacy-unowned, or non-completed documents to prevent cross-tenant existence probing.
    """
    resolved_uid = parse_tenant_user_id(user_id)
    try:
        normalized_ids = normalize_doc_ids_filter(
            doc_ids,
            min_docs=min_docs,
            max_docs=max_docs,
        )
    except ValueError as exc:
        raise InvalidDocumentSelectionError(str(exc)) from exc

    assert normalized_ids is not None

    try:
        rows = db_session.execute(
            select(Document).where(
                Document.doc_id.in_(list(normalized_ids)),
                document_access_filter(resolved_uid),
                Document.status == STATUS_COMPLETED,
            )
        ).scalars().all()
    except SQLAlchemyError as exc:
        raise MultiDocRetrievalError(
            "Database failure while validating accessible documents."
        ) from exc

    by_doc_id = {doc.doc_id: doc for doc in rows}
    if len(by_doc_id) != len(normalized_ids):
        raise MultiDocNotFoundError(
            "One or more requested documents were not found or are not ready for retrieval."
        )

    return [
        {
            "doc_id": by_doc_id[did].doc_id,
            "title": by_doc_id[did].title,
            "page_count": int(by_doc_id[did].page_count),
            "is_shared": bool(by_doc_id[did].is_shared),
        }
        for did in normalized_ids
    ]


def _to_balanced_passage(
    passage: RetrievedPassage,
    *,
    doc_rank: int,
) -> BalancedPassage:
    text = str(passage["text"])
    return {
        "chunk_id": str(passage["chunk_id"]),
        "doc_id": str(passage["doc_id"]),
        "document_title": str(passage["document_title"]),
        "page": int(passage["page"]),
        "text": text,
        "excerpt": text,
        "score": float(passage["score"]),
        "doc_rank": doc_rank,
    }


def _round_robin_merge(
    ordered_doc_ids: Sequence[str],
    passages_by_doc: dict[str, list[BalancedPassage]],
    *,
    max_total_passages: int | None = None,
) -> list[BalancedPassage]:
    """Deterministically merge per-document lists round-robin, deduplicated by ``chunk_id``."""
    merged: list[BalancedPassage] = []
    seen_chunk_ids: set[str] = set()
    max_depth = max((len(passages_by_doc[did]) for did in ordered_doc_ids), default=0)

    for depth_idx in range(max_depth):
        for did in ordered_doc_ids:
            bucket = passages_by_doc[did]
            if depth_idx >= len(bucket):
                continue
            item = bucket[depth_idx]
            if item["chunk_id"] in seen_chunk_ids:
                continue
            seen_chunk_ids.add(item["chunk_id"])
            merged.append(item)
            if max_total_passages is not None and len(merged) >= max_total_passages:
                return merged

    return merged


def retrieve_balanced_by_documents(
    question: str,
    db_session: Session,
    dispatcher: RetrievalDispatcher | Any,
    *,
    user_id: uuid.UUID | str | None,
    doc_ids: Sequence[str] | None,
    method: RetrievalMethod | str = DEFAULT_MULTI_DOC_METHOD,
    top_k_per_doc: int = DEFAULT_TOP_K_PER_DOC,
    candidate_k: int | None = None,
    max_total_passages: int | None = None,
) -> MultiDocRetrievalResult:
    """Retrieve and deterministically balance evidence across 2–5 authorized documents."""
    if not isinstance(question, str) or not question.strip():
        raise InvalidDocumentSelectionError("question must be a non-empty string.")
    normalized_question = question.strip()

    max_per_doc = max(1, int(get_settings().retrieval_max_top_k))
    resolved_top_k_per_doc = _validate_positive_bounded_int(
        top_k_per_doc,
        "top_k_per_doc",
        min_value=1,
        max_value=max_per_doc,
    )
    resolved_candidate_k = (
        _validate_positive_bounded_int(
            candidate_k,
            "candidate_k",
            min_value=MIN_CANDIDATE_K,
            max_value=MAX_CANDIDATE_K,
        )
        if candidate_k is not None
        else None
    )
    resolved_max_total = (
        _validate_positive_bounded_int(
            max_total_passages,
            "max_total_passages",
            min_value=MIN_TOTAL_PASSAGES,
            max_value=MAX_TOTAL_PASSAGES,
        )
        if max_total_passages is not None
        else None
    )

    resolved_uid = parse_tenant_user_id(user_id)
    validated_docs = validate_accessible_documents(
        db_session,
        user_id=resolved_uid,
        doc_ids=doc_ids,
    )
    ordered_doc_ids = [doc["doc_id"] for doc in validated_docs]
    if resolved_max_total is not None and resolved_max_total < len(ordered_doc_ids):
        raise InvalidDocumentSelectionError(
            f"max_total_passages ({resolved_max_total}) must be at least the number of "
            f"selected documents ({len(ordered_doc_ids)}) to allow balanced retrieval."
        )

    passages_by_doc: dict[str, list[BalancedPassage]] = {}
    seen_global_chunks: set[str] = set()

    for target_doc_id in ordered_doc_ids:
        retrieve_kwargs: dict[str, Any] = {
            "method": method,
            "question": normalized_question,
            "db_session": db_session,
            "user_id": resolved_uid,
            "top_k": resolved_top_k_per_doc,
            "doc_id": target_doc_id,
        }
        if resolved_candidate_k is not None:
            retrieve_kwargs["candidate_k"] = resolved_candidate_k

        try:
            raw_results = list(dispatcher.retrieve(**retrieve_kwargs))
        except MissingTenantContextError:
            raise
        except UnknownRetrievalMethodError as exc:
            raise InvalidDocumentSelectionError(str(exc)) from exc
        except RetrievalDispatcherError as exc:
            raise MultiDocRetrievalError(
                f"Multi-document retrieval failed: {exc}"
            ) from exc
        except Exception as exc:
            raise MultiDocRetrievalError(
                f"Unexpected failure during multi-document retrieval: {exc}"
            ) from exc

        doc_bucket: list[BalancedPassage] = []
        for item in raw_results:
            if str(item.get("doc_id", "")).strip() != target_doc_id:
                continue
            chunk_id = str(item["chunk_id"])
            if chunk_id in seen_global_chunks:
                continue
            seen_global_chunks.add(chunk_id)
            doc_bucket.append(_to_balanced_passage(item, doc_rank=len(doc_bucket) + 1))
            if len(doc_bucket) >= resolved_top_k_per_doc:
                break

        passages_by_doc[target_doc_id] = doc_bucket

    merged_passages = _round_robin_merge(
        ordered_doc_ids,
        passages_by_doc,
        max_total_passages=resolved_max_total,
    )
    return {
        "selected_doc_ids": ordered_doc_ids,
        "documents": validated_docs,
        "passages": merged_passages,
        "passages_by_doc": passages_by_doc,
        "per_doc_counts": {
            did: len(passages_by_doc[did]) for did in ordered_doc_ids
        },
    }
