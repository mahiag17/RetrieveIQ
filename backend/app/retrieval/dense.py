"""Dense semantic retrieval combining Qdrant similarity search with PostgreSQL text lookup."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any, TypedDict

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Document, DocumentChunk
from app.retrieval.embedder import EmbeddingError, EmbeddingGenerator
from app.retrieval.tenant import (
    MissingTenantContextError,
    document_access_filter,
    normalize_document_filters,
    parse_tenant_user_id,
    shared_document_filter,
    validate_qdrant_filter,
)
from app.retrieval.vector_store import QdrantVectorStore, VectorStoreError


class DenseRetrievalError(RuntimeError):
    """Raised when dense retrieval fails across embedding, vector search, or PostgreSQL."""


class RetrievedPassage(TypedDict):
    """Grounded passage payload hydrated from PostgreSQL using Qdrant hits."""

    chunk_id: str
    doc_id: str
    document_title: str
    page: int
    text: str
    score: float


class DenseRetriever:
    """Retrieves top-k ranked passages by searching Qdrant and hydrating text from PostgreSQL."""

    def __init__(
        self,
        embedder: EmbeddingGenerator | None = None,
        vector_store: QdrantVectorStore | None = None,
        default_top_k: int | None = None,
    ) -> None:
        settings = get_settings()
        self.embedder = embedder or EmbeddingGenerator()
        self.vector_store = vector_store or QdrantVectorStore()
        resolved_top_k = settings.retrieval_top_k if default_top_k is None else default_top_k
        if isinstance(resolved_top_k, bool) or not isinstance(resolved_top_k, int) or resolved_top_k <= 0:
            raise ValueError(f"default_top_k must be a positive integer, got {resolved_top_k!r}.")
        self.default_top_k = resolved_top_k

    def _validate_query_args(
        self,
        question: str,
        top_k: int | None,
        doc_id: str | None,
        doc_ids: Sequence[str] | None = None,
    ) -> tuple[str, int, str | None, tuple[str, ...] | None]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        resolved_top_k = self.default_top_k if top_k is None else top_k
        if isinstance(resolved_top_k, bool) or not isinstance(resolved_top_k, int) or resolved_top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {resolved_top_k!r}.")

        normalized_doc_id, normalized_doc_ids = normalize_document_filters(
            doc_id, doc_ids
        )
        return question.strip(), resolved_top_k, normalized_doc_id, normalized_doc_ids

    def _hydrate_hits(
        self,
        db_session: Session,
        hits: Sequence[dict[str, Any]],
        *,
        visibility_predicate: Any | None,
        normalized_doc_id: str | None,
        normalized_doc_ids: tuple[str, ...] | None = None,
    ) -> list[RetrievedPassage]:
        if not hits:
            return []

        chunk_ids = [hit["chunk_id"] for hit in hits]
        where_clauses: list[Any] = [DocumentChunk.chunk_id.in_(chunk_ids)]
        if visibility_predicate is not None:
            where_clauses.append(visibility_predicate)
        if normalized_doc_id is not None:
            where_clauses.append(Document.doc_id == normalized_doc_id)
        elif normalized_doc_ids is not None:
            where_clauses.append(Document.doc_id.in_(list(normalized_doc_ids)))

        try:
            rows = db_session.execute(
                select(
                    DocumentChunk.chunk_id,
                    DocumentChunk.doc_id,
                    DocumentChunk.page,
                    DocumentChunk.text,
                    Document.title,
                )
                .join(Document, DocumentChunk.document_id == Document.id)
                .where(*where_clauses)
            ).all()
        except SQLAlchemyError as exc:
            raise DenseRetrievalError(
                f"PostgreSQL lookup for retrieved chunks failed: {exc}"
            ) from exc

        chunk_map = {
            row.chunk_id: {
                "doc_id": row.doc_id,
                "page": int(row.page),
                "text": row.text,
                "document_title": row.title,
            }
            for row in rows
        }

        passages: list[RetrievedPassage] = []
        for hit in hits:
            record = chunk_map.get(hit["chunk_id"])
            if record is None or not record["text"] or record["page"] < 1:
                continue
            passages.append(
                {
                    "chunk_id": hit["chunk_id"],
                    "doc_id": record["doc_id"],
                    "document_title": record["document_title"],
                    "page": record["page"],
                    "text": record["text"],
                    "score": float(hit["score"]),
                }
            )

        return passages

    def retrieve(
        self,
        question: str,
        db_session: Session,
        *,
        user_id: uuid.UUID | str | None = None,
        top_k: int | None = None,
        doc_id: str | None = None,
        doc_ids: Sequence[str] | None = None,
        query_filter: Any | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve top-k tenant-isolated passages for an authenticated user."""
        resolved_uid = parse_tenant_user_id(user_id)
        normalized_q, resolved_top_k, normalized_doc_id, normalized_doc_ids = (
            self._validate_query_args(question, top_k, doc_id, doc_ids=doc_ids)
        )
        validate_qdrant_filter(query_filter)

        try:
            query_vector = self.embedder.embed_query(normalized_q)
            search_kwargs: dict[str, Any] = {
                "top_k": resolved_top_k,
                "doc_id": normalized_doc_id,
                "user_id": resolved_uid,
            }
            if normalized_doc_ids is not None:
                search_kwargs["doc_ids"] = list(normalized_doc_ids)
            if query_filter is not None:
                search_kwargs["query_filter"] = query_filter
            hits = self.vector_store.search(query_vector, **search_kwargs)
        except MissingTenantContextError:
            raise
        except (EmbeddingError, VectorStoreError) as exc:
            raise DenseRetrievalError(f"Vector search failed: {exc}") from exc

        return self._hydrate_hits(
            db_session,
            hits,
            visibility_predicate=document_access_filter(resolved_uid),
            normalized_doc_id=normalized_doc_id,
            normalized_doc_ids=normalized_doc_ids,
        )

    def retrieve_shared(
        self,
        question: str,
        db_session: Session,
        *,
        top_k: int | None = None,
        doc_id: str | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve passages restricted strictly to shared benchmark documents."""
        normalized_q, resolved_top_k, normalized_doc_id, normalized_doc_ids = (
            self._validate_query_args(question, top_k, doc_id, doc_ids=doc_ids)
        )

        try:
            query_vector = self.embedder.embed_query(normalized_q)
            search_kwargs: dict[str, Any] = {
                "top_k": resolved_top_k,
                "doc_id": normalized_doc_id,
            }
            if normalized_doc_ids is not None:
                search_kwargs["doc_ids"] = list(normalized_doc_ids)
            hits = self.vector_store.search_shared(query_vector, **search_kwargs)
        except (EmbeddingError, VectorStoreError) as exc:
            raise DenseRetrievalError(f"Shared vector search failed: {exc}") from exc

        return self._hydrate_hits(
            db_session,
            hits,
            visibility_predicate=shared_document_filter(),
            normalized_doc_id=normalized_doc_id,
            normalized_doc_ids=normalized_doc_ids,
        )

    def retrieve_unrestricted_for_benchmark(
        self,
        question: str,
        db_session: Session,
        *,
        top_k: int | None = None,
        doc_id: str | None = None,
        doc_ids: Sequence[str] | None = None,
        trusted_benchmark: bool = True,
    ) -> list[RetrievedPassage]:
        """Explicit internal benchmark retrieval without tenant filtering (trusted CLI only)."""
        if trusted_benchmark is not True:
            raise MissingTenantContextError(
                "retrieve_unrestricted_for_benchmark requires trusted_benchmark=True."
            )
        normalized_q, resolved_top_k, normalized_doc_id, normalized_doc_ids = (
            self._validate_query_args(question, top_k, doc_id, doc_ids=doc_ids)
        )

        try:
            query_vector = self.embedder.embed_query(normalized_q)
            search_kwargs: dict[str, Any] = {
                "top_k": resolved_top_k,
                "doc_id": normalized_doc_id,
                "trusted_benchmark": True,
            }
            if normalized_doc_ids is not None:
                search_kwargs["doc_ids"] = list(normalized_doc_ids)
            hits = self.vector_store.search_benchmark_unrestricted(
                query_vector,
                **search_kwargs,
            )
        except (EmbeddingError, VectorStoreError) as exc:
            raise DenseRetrievalError(f"Vector search failed: {exc}") from exc

        return self._hydrate_hits(
            db_session,
            hits,
            visibility_predicate=None,
            normalized_doc_id=normalized_doc_id,
            normalized_doc_ids=normalized_doc_ids,
        )
