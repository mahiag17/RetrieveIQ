"""Dense semantic retrieval combining Qdrant similarity search with PostgreSQL text lookup."""

from __future__ import annotations

from typing import TypedDict

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Document, DocumentChunk
from app.retrieval.embedder import EmbeddingError, EmbeddingGenerator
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

    def retrieve(
        self,
        question: str,
        db_session: Session,
        *,
        top_k: int | None = None,
        doc_id: str | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve ranked passages for ``question`` with exact PostgreSQL text and page metadata."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        resolved_top_k = self.default_top_k if top_k is None else top_k
        if isinstance(resolved_top_k, bool) or not isinstance(resolved_top_k, int) or resolved_top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {resolved_top_k!r}.")

        if doc_id is not None and (not isinstance(doc_id, str) or not doc_id.strip()):
            raise ValueError("doc_id filter must be a non-empty string when provided.")

        try:
            query_vector = self.embedder.embed_query(question.strip())
            hits = self.vector_store.search(
                query_vector,
                top_k=resolved_top_k,
                doc_id=doc_id.strip() if doc_id is not None else None,
            )
        except (EmbeddingError, VectorStoreError) as exc:
            raise DenseRetrievalError(f"Vector search failed: {exc}") from exc

        if not hits:
            return []

        chunk_ids = [hit["chunk_id"] for hit in hits]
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
                .where(DocumentChunk.chunk_id.in_(chunk_ids))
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
