"""BM25 keyword retrieval index built over PostgreSQL document chunks."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rank_bm25 import BM25Okapi
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Document, DocumentChunk
from app.db.session import SessionLocal
from app.retrieval.dense import RetrievedPassage

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class BM25RetrievalError(RuntimeError):
    """Raised when loading chunks from PostgreSQL or querying BM25 fails."""


@dataclass(frozen=True)
class _IndexedChunk:
    """In-memory metadata record aligned by index with the BM25 corpus."""

    chunk_id: str
    doc_id: str
    document_title: str
    page: int
    text: str


def tokenize_text(text: str) -> list[str]:
    """Tokenize text consistently for BM25 indexing and querying.

    Lowercases input and extracts alphanumeric terms, splitting punctuation and
    compound separators (e.g. ``self-attention`` -> ``['self', 'attention']``).
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}.")
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Keyword-based BM25 retriever backed by PostgreSQL ``document_chunks``."""

    def __init__(
        self,
        default_top_k: int | None = None,
        *,
        tokenizer: Callable[[str], list[str]] | None = None,
        session_factory: Callable[[], Session] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        settings = get_settings()
        resolved_top_k = settings.retrieval_top_k if default_top_k is None else default_top_k
        if isinstance(resolved_top_k, bool) or not isinstance(resolved_top_k, int) or resolved_top_k <= 0:
            raise ValueError(f"default_top_k must be a positive integer, got {resolved_top_k!r}.")

        if tokenizer is not None and not callable(tokenizer):
            raise ValueError("tokenizer must be callable.")
        if session_factory is not None and not callable(session_factory):
            raise ValueError("session_factory must be callable.")

        self.default_top_k = resolved_top_k
        self._tokenizer = tokenizer or tokenize_text
        self._session_factory = session_factory or SessionLocal
        self._k1 = float(k1)
        self._b = float(b)

        self._lock = threading.RLock()
        self._bm25: BM25Okapi | None = None
        self._entries: list[_IndexedChunk] = []
        self._built = False
        self._corpus_signature: tuple[int, Any] | None = None

    @property
    def is_built(self) -> bool:
        """Return True if the index has been built from PostgreSQL."""
        with self._lock:
            return self._built

    @property
    def corpus_size(self) -> int:
        """Return the number of indexed chunks currently in memory."""
        with self._lock:
            return len(self._entries)

    def _fetch_corpus_signature(self, session: Session) -> tuple[int, Any]:
        """Fetch a lightweight signature to detect PostgreSQL chunk changes."""
        try:
            count, latest_created = session.execute(
                select(
                    func.count(DocumentChunk.chunk_id),
                    func.max(DocumentChunk.created_at),
                )
            ).one()
            return int(count or 0), latest_created
        except SQLAlchemyError as exc:
            raise BM25RetrievalError(
                f"Failed to check PostgreSQL chunk corpus status: {exc}"
            ) from exc

    def _load_chunks(self, session: Session) -> tuple[list[_IndexedChunk], tuple[int, Any]]:
        """Load all chunks and document titles from PostgreSQL."""
        try:
            rows = session.execute(
                select(
                    DocumentChunk.chunk_id,
                    DocumentChunk.doc_id,
                    DocumentChunk.page,
                    DocumentChunk.text,
                    DocumentChunk.created_at,
                    Document.title,
                )
                .join(Document, DocumentChunk.document_id == Document.id)
                .order_by(DocumentChunk.doc_id, DocumentChunk.page, DocumentChunk.chunk_id)
            ).all()
        except SQLAlchemyError as exc:
            raise BM25RetrievalError(
                f"Failed to load document chunks from PostgreSQL: {exc}"
            ) from exc

        entries: list[_IndexedChunk] = []
        latest_created: Any = None
        for row in rows:
            if not row.text or int(row.page) < 1:
                continue
            entries.append(
                _IndexedChunk(
                    chunk_id=row.chunk_id,
                    doc_id=row.doc_id,
                    document_title=row.title,
                    page=int(row.page),
                    text=row.text,
                )
            )
            if row.created_at is not None and (
                latest_created is None or row.created_at > latest_created
            ):
                latest_created = row.created_at

        signature = (len(rows), latest_created)
        return entries, signature

    def _build_with_session(self, session: Session) -> int:
        entries, signature = self._load_chunks(session)
        tokenized_corpus = [self._tokenizer(entry.text) for entry in entries]

        bm25_model = (
            BM25Okapi(tokenized_corpus, k1=self._k1, b=self._b)
            if entries
            else None
        )

        with self._lock:
            self._entries = entries
            self._bm25 = bm25_model
            self._corpus_signature = signature
            self._built = True
            return len(self._entries)

    def build_index(self, db_session: Session | None = None) -> int:
        """Build or rebuild the BM25 index from PostgreSQL chunks.

        Args:
            db_session: Optional SQLAlchemy session. If omitted, creates a
                short-lived session via ``session_factory``.

        Returns:
            Total number of indexed chunks.
        """
        if db_session is not None:
            return self._build_with_session(db_session)

        with self._session_factory() as session:
            return self._build_with_session(session)

    def rebuild(self, db_session: Session | None = None) -> int:
        """Force a full rebuild of the BM25 index from PostgreSQL."""
        return self.build_index(db_session=db_session)

    def _ensure_fresh_index(
        self,
        db_session: Session | None,
        *,
        auto_refresh: bool,
    ) -> None:
        """Ensure the index is built and not stale relative to PostgreSQL."""
        with self._lock:
            already_built = self._built
            known_signature = self._corpus_signature

        if not already_built:
            self.build_index(db_session=db_session)
            return

        if not auto_refresh:
            return

        if db_session is not None:
            current_sig = self._fetch_corpus_signature(db_session)
            if current_sig != known_signature:
                self._build_with_session(db_session)
        else:
            with self._session_factory() as session:
                current_sig = self._fetch_corpus_signature(session)
                if current_sig != known_signature:
                    self._build_with_session(session)

    def retrieve(
        self,
        question: str,
        db_session: Session | None = None,
        *,
        top_k: int | None = None,
        doc_id: str | None = None,
        auto_refresh: bool = True,
    ) -> list[RetrievedPassage]:
        """Retrieve top-k keyword-matching passages ranked by BM25 score.

        Args:
            question: Non-empty natural-language query string.
            db_session: Optional SQLAlchemy session used to build/refresh index.
            top_k: Maximum number of passages to return (defaults to settings).
            doc_id: Optional document identifier filter.
            auto_refresh: Whether to verify index freshness against PostgreSQL.

        Returns:
            List of ``RetrievedPassage`` dictionaries ordered by descending BM25 score.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        resolved_top_k = self.default_top_k if top_k is None else top_k
        if isinstance(resolved_top_k, bool) or not isinstance(resolved_top_k, int) or resolved_top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {resolved_top_k!r}.")

        normalized_doc_id: str | None = None
        if doc_id is not None:
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError("doc_id filter must be a non-empty string when provided.")
            normalized_doc_id = doc_id.strip()

        self._ensure_fresh_index(db_session, auto_refresh=auto_refresh)

        query_tokens = self._tokenizer(question.strip())
        if not query_tokens:
            return []

        query_token_set = set(query_tokens)

        with self._lock:
            if self._bm25 is None or not self._entries:
                return []

            if normalized_doc_id is not None:
                candidate_indices = [
                    idx
                    for idx, entry in enumerate(self._entries)
                    if entry.doc_id == normalized_doc_id
                ]
            else:
                candidate_indices = list(range(len(self._entries)))

            if not candidate_indices:
                return []

            # Restrict scoring to chunks containing at least one query token so
            # unrelated chunks never pad top_k results.
            matching_indices = [
                idx
                for idx in candidate_indices
                if any(token in self._bm25.doc_freqs[idx] for token in query_token_set)
            ]
            if not matching_indices:
                return []

            scores = self._bm25.get_batch_scores(query_tokens, matching_indices)
            ranked = sorted(
                zip(matching_indices, scores),
                key=lambda pair: (-float(pair[1]), pair[0]),
            )[:resolved_top_k]

            passages: list[RetrievedPassage] = []
            for idx, score in ranked:
                entry = self._entries[idx]
                passages.append(
                    {
                        "chunk_id": entry.chunk_id,
                        "doc_id": entry.doc_id,
                        "document_title": entry.document_title,
                        "page": entry.page,
                        "text": entry.text,
                        "score": float(score),
                    }
                )
            return passages
