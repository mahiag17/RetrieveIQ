"""BM25 keyword retrieval index built over PostgreSQL document chunks."""

from __future__ import annotations

import re
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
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
from app.retrieval.tenant import (
    MissingTenantContextError,
    document_access_filter,
    matches_qdrant_filter,
    normalize_document_filters,
    parse_tenant_user_id,
    validate_qdrant_filter,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
DEFAULT_MAX_CACHED_TENANTS = 64

_ScopeKey = tuple[str, str | None]
_BENCHMARK_SCOPE: _ScopeKey = ("benchmark_unrestricted", None)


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
    user_id: str | None = None
    is_shared: bool = False


@dataclass
class _ScopedBM25Index:
    """Isolated BM25 corpus and model scoped to a single tenant or benchmark view."""

    entries: list[_IndexedChunk]
    bm25: BM25Okapi | None
    signature: Any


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
    """Keyword-based BM25 retriever with strict per-tenant corpus isolation."""

    def __init__(
        self,
        default_top_k: int | None = None,
        *,
        tokenizer: Callable[[str], list[str]] | None = None,
        session_factory: Callable[[], Session] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        max_cached_tenants: int = DEFAULT_MAX_CACHED_TENANTS,
    ) -> None:
        settings = get_settings()
        resolved_top_k = settings.retrieval_top_k if default_top_k is None else default_top_k
        if isinstance(resolved_top_k, bool) or not isinstance(resolved_top_k, int) or resolved_top_k <= 0:
            raise ValueError(f"default_top_k must be a positive integer, got {resolved_top_k!r}.")

        if tokenizer is not None and not callable(tokenizer):
            raise ValueError("tokenizer must be callable.")
        if session_factory is not None and not callable(session_factory):
            raise ValueError("session_factory must be callable.")
        if isinstance(max_cached_tenants, bool) or not isinstance(max_cached_tenants, int) or max_cached_tenants <= 0:
            raise ValueError(
                f"max_cached_tenants must be a positive integer, got {max_cached_tenants!r}."
            )

        self.default_top_k = resolved_top_k
        self._tokenizer = tokenizer or tokenize_text
        self._session_factory = session_factory or SessionLocal
        self._k1 = float(k1)
        self._b = float(b)
        self._max_cached_tenants = max_cached_tenants

        self._lock = threading.RLock()
        self._indices_by_scope: OrderedDict[_ScopeKey, _ScopedBM25Index] = OrderedDict()
        self._last_scope: _ScopeKey | None = None

    @staticmethod
    def _tenant_scope(user_id: uuid.UUID | str | None) -> _ScopeKey:
        resolved_uid = parse_tenant_user_id(user_id)
        return ("tenant", str(resolved_uid))

    @staticmethod
    def _corpus_filter_for_scope(scope_key: _ScopeKey) -> Any | None:
        scope_type, scope_val = scope_key
        if scope_type == "tenant":
            assert scope_val is not None
            return document_access_filter(scope_val)
        if scope_type == "benchmark_unrestricted":
            return None
        raise BM25RetrievalError(f"Unknown BM25 scope key: {scope_key!r}.")

    @property
    def is_built(self) -> bool:
        """Return True if at least one scoped BM25 index has been built."""
        with self._lock:
            return len(self._indices_by_scope) > 0

    @property
    def corpus_size(self) -> int:
        """Return chunk count of the most recently built scope (or benchmark scope)."""
        with self._lock:
            if _BENCHMARK_SCOPE in self._indices_by_scope:
                return len(self._indices_by_scope[_BENCHMARK_SCOPE].entries)
            if self._last_scope is not None and self._last_scope in self._indices_by_scope:
                return len(self._indices_by_scope[self._last_scope].entries)
            return 0

    def corpus_size_for_user(self, user_id: uuid.UUID | str) -> int:
        """Return the cached chunk count for the specified tenant user."""
        scope = self._tenant_scope(user_id)
        with self._lock:
            cached = self._indices_by_scope.get(scope)
            return len(cached.entries) if cached is not None else 0

    def _fetch_corpus_signature(
        self,
        session: Session,
        scope_key: _ScopeKey,
    ) -> tuple[Any, ...]:
        """Fetch a lightweight tenant-scoped signature detecting chunk or ownership changes."""
        try:
            stmt = (
                select(
                    Document.id,
                    Document.user_id,
                    Document.is_shared,
                    func.count(DocumentChunk.chunk_id),
                    func.max(DocumentChunk.created_at),
                )
                .outerjoin(DocumentChunk, Document.id == DocumentChunk.document_id)
                .group_by(Document.id, Document.user_id, Document.is_shared)
                .order_by(Document.id)
            )
            predicate = self._corpus_filter_for_scope(scope_key)
            if predicate is not None:
                stmt = stmt.where(predicate)
            rows = session.execute(stmt).all()
            return tuple(
                (
                    str(row[0]),
                    str(row[1]) if row[1] is not None else None,
                    bool(row[2]),
                    int(row[3] or 0),
                    row[4],
                )
                for row in rows
            )
        except SQLAlchemyError as exc:
            raise BM25RetrievalError(
                f"Failed to check PostgreSQL chunk corpus status: {exc}"
            ) from exc

    def _load_chunks(
        self,
        session: Session,
        scope_key: _ScopeKey,
    ) -> tuple[list[_IndexedChunk], tuple[Any, ...]]:
        """Load only chunks authorized for ``scope_key`` and compute its signature."""
        predicate = self._corpus_filter_for_scope(scope_key)
        try:
            stmt = (
                select(
                    DocumentChunk.chunk_id,
                    DocumentChunk.doc_id,
                    DocumentChunk.page,
                    DocumentChunk.text,
                    Document.title,
                    Document.user_id,
                    Document.is_shared,
                )
                .join(Document, DocumentChunk.document_id == Document.id)
                .order_by(DocumentChunk.doc_id, DocumentChunk.page, DocumentChunk.chunk_id)
            )
            if predicate is not None:
                stmt = stmt.where(predicate)
            rows = session.execute(stmt).all()
        except SQLAlchemyError as exc:
            raise BM25RetrievalError(
                f"Failed to load document chunks from PostgreSQL: {exc}"
            ) from exc

        entries: list[_IndexedChunk] = []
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
                    user_id=str(row.user_id) if row.user_id is not None else None,
                    is_shared=bool(row.is_shared),
                )
            )

        signature = self._fetch_corpus_signature(session, scope_key)
        return entries, signature

    def _build_with_session(self, session: Session, scope_key: _ScopeKey) -> int:
        entries, signature = self._load_chunks(session, scope_key)
        tokenized_corpus = [self._tokenizer(entry.text) for entry in entries]

        bm25_model = (
            BM25Okapi(tokenized_corpus, k1=self._k1, b=self._b)
            if entries
            else None
        )
        scoped_index = _ScopedBM25Index(
            entries=entries,
            bm25=bm25_model,
            signature=signature,
        )

        with self._lock:
            self._indices_by_scope[scope_key] = scoped_index
            self._indices_by_scope.move_to_end(scope_key)
            self._last_scope = scope_key
            while len(self._indices_by_scope) > self._max_cached_tenants:
                evict_key = next(
                    (key for key in self._indices_by_scope if key != _BENCHMARK_SCOPE),
                    None,
                )
                if evict_key is None:
                    evict_key = next(iter(self._indices_by_scope))
                del self._indices_by_scope[evict_key]
            return len(entries)

    def _build_scope(self, db_session: Session | None, scope_key: _ScopeKey) -> int:
        if db_session is not None:
            return self._build_with_session(db_session, scope_key)
        with self._session_factory() as session:
            return self._build_with_session(session, scope_key)

    def build_index(
        self,
        db_session: Session | None = None,
        *,
        user_id: uuid.UUID | str | None = None,
    ) -> int:
        """Build or rebuild the tenant-isolated BM25 index for ``user_id``."""
        scope = self._tenant_scope(user_id)
        return self._build_scope(db_session, scope)

    def rebuild(
        self,
        db_session: Session | None = None,
        *,
        user_id: uuid.UUID | str | None = None,
    ) -> int:
        """Force a full rebuild of the tenant-isolated BM25 index."""
        return self.build_index(db_session=db_session, user_id=user_id)

    def build_benchmark_index_unrestricted(
        self,
        db_session: Session | None = None,
        *,
        trusted_benchmark: bool = True,
    ) -> int:
        """Explicit internal benchmark index build without tenant filtering (CLI use only)."""
        if trusted_benchmark is not True:
            raise MissingTenantContextError(
                "build_benchmark_index_unrestricted requires trusted_benchmark=True."
            )
        return self._build_scope(db_session, _BENCHMARK_SCOPE)

    def _ensure_fresh_index(
        self,
        db_session: Session | None,
        *,
        scope_key: _ScopeKey,
        auto_refresh: bool,
    ) -> _ScopedBM25Index:
        """Ensure the scope-specific index is built and fresh relative to PostgreSQL."""
        with self._lock:
            cached = self._indices_by_scope.get(scope_key)
            if cached is not None:
                self._indices_by_scope.move_to_end(scope_key)

        if cached is None:
            self._build_scope(db_session, scope_key)
            with self._lock:
                return self._indices_by_scope[scope_key]

        if not auto_refresh:
            return cached

        if db_session is not None:
            current_sig = self._fetch_corpus_signature(db_session, scope_key)
            if current_sig != cached.signature:
                self._build_with_session(db_session, scope_key)
        else:
            with self._session_factory() as session:
                current_sig = self._fetch_corpus_signature(session, scope_key)
                if current_sig != cached.signature:
                    self._build_with_session(session, scope_key)

        with self._lock:
            return self._indices_by_scope[scope_key]

    def _score_scope(
        self,
        question: str,
        db_session: Session | None,
        *,
        scope_key: _ScopeKey,
        top_k: int | None,
        doc_id: str | None,
        doc_ids: Sequence[str] | None = None,
        auto_refresh: bool,
        query_filter: Any | None = None,
    ) -> list[RetrievedPassage]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        resolved_top_k = self.default_top_k if top_k is None else top_k
        if isinstance(resolved_top_k, bool) or not isinstance(resolved_top_k, int) or resolved_top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {resolved_top_k!r}.")

        normalized_doc_id, normalized_doc_ids = normalize_document_filters(
            doc_id, doc_ids
        )
        allowed_doc_ids = (
            set(normalized_doc_ids) if normalized_doc_ids is not None else None
        )

        resolved_filter = validate_qdrant_filter(query_filter)

        scoped_index = self._ensure_fresh_index(
            db_session,
            scope_key=scope_key,
            auto_refresh=auto_refresh,
        )

        query_tokens = self._tokenizer(question.strip())
        if not query_tokens:
            return []

        query_token_set = set(query_tokens)

        with self._lock:
            bm25_model = scoped_index.bm25
            entries = scoped_index.entries
            if bm25_model is None or not entries:
                return []

            candidate_indices: list[int] = []
            for idx, entry in enumerate(entries):
                if normalized_doc_id is not None and entry.doc_id != normalized_doc_id:
                    continue
                if allowed_doc_ids is not None and entry.doc_id not in allowed_doc_ids:
                    continue
                if resolved_filter is not None:
                    entry_payload = {
                        "chunk_id": entry.chunk_id,
                        "doc_id": entry.doc_id,
                        "page": entry.page,
                        "user_id": entry.user_id,
                        "is_shared": entry.is_shared,
                    }
                    if not matches_qdrant_filter(entry_payload, resolved_filter):
                        continue
                candidate_indices.append(idx)

            if not candidate_indices:
                return []

            matching_indices = [
                idx
                for idx in candidate_indices
                if any(token in bm25_model.doc_freqs[idx] for token in query_token_set)
            ]
            if not matching_indices:
                return []

            scores = bm25_model.get_batch_scores(query_tokens, matching_indices)
            ranked = sorted(
                zip(matching_indices, scores),
                key=lambda pair: (-float(pair[1]), pair[0]),
            )[:resolved_top_k]

            passages: list[RetrievedPassage] = []
            for idx, score in ranked:
                entry = entries[idx]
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
            return passages[:resolved_top_k]

    def retrieve(
        self,
        question: str,
        db_session: Session | None = None,
        *,
        user_id: uuid.UUID | str | None = None,
        top_k: int | None = None,
        doc_id: str | None = None,
        doc_ids: Sequence[str] | None = None,
        auto_refresh: bool = True,
        query_filter: Any | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve top-k keyword-matching passages scoped strictly to ``user_id`` + shared."""
        scope = self._tenant_scope(user_id)
        return self._score_scope(
            question,
            db_session,
            scope_key=scope,
            top_k=top_k,
            doc_id=doc_id,
            doc_ids=doc_ids,
            auto_refresh=auto_refresh,
            query_filter=query_filter,
        )

    def retrieve_unrestricted_for_benchmark(
        self,
        question: str,
        db_session: Session | None = None,
        *,
        top_k: int | None = None,
        doc_id: str | None = None,
        doc_ids: Sequence[str] | None = None,
        auto_refresh: bool = True,
        trusted_benchmark: bool = True,
    ) -> list[RetrievedPassage]:
        """Explicit internal benchmark BM25 retrieval without tenant filtering (CLI use only)."""
        if trusted_benchmark is not True:
            raise MissingTenantContextError(
                "retrieve_unrestricted_for_benchmark requires trusted_benchmark=True."
            )
        return self._score_scope(
            question,
            db_session,
            scope_key=_BENCHMARK_SCOPE,
            top_k=top_k,
            doc_id=doc_id,
            doc_ids=doc_ids,
            auto_refresh=auto_refresh,
        )
