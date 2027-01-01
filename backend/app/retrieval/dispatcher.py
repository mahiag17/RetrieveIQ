"""Unified retrieval dispatcher supporting BM25, dense, hybrid, and reranked retrieval."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from enum import Enum
from typing import Any

from sqlalchemy.orm import Session

from app.config import get_settings
from app.retrieval.bm25_index import BM25RetrievalError, BM25Retriever
from app.retrieval.dense import DenseRetrievalError, DenseRetriever, RetrievedPassage
from app.retrieval.hybrid import (
    DEFAULT_CANDIDATE_K,
    HybridRetrievalError,
    HybridRetriever,
)
from app.retrieval.reranker import (
    CrossEncoderReranker,
    RerankerConfigurationError,
    RerankingError,
)
from app.retrieval.tenant import (
    MissingTenantContextError,
    filter_passages_by_document_selection,
    normalize_document_filters,
    parse_tenant_user_id,
    validate_qdrant_filter,
)


class RetrievalMethod(str, Enum):
    """Supported retrieval strategies for ``RetrievalDispatcher``."""

    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class RetrievalDispatcherError(RuntimeError):
    """Raised when dispatched retrieval fails in an underlying component."""


class UnknownRetrievalMethodError(RetrievalDispatcherError, ValueError):
    """Raised when an unsupported retrieval method name is requested."""


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate that a retrieval limit is a strictly positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _normalize_method(method: RetrievalMethod | str) -> RetrievalMethod:
    """Validate and resolve a retrieval method name into ``RetrievalMethod``."""
    if isinstance(method, RetrievalMethod):
        return method
    if not isinstance(method, str):
        raise UnknownRetrievalMethodError(
            f"Unsupported retrieval method: {method!r}. Expected one of: "
            f"{', '.join(m.value for m in RetrievalMethod)}."
        )

    normalized = method.strip().lower()
    try:
        return RetrievalMethod(normalized)
    except ValueError as exc:
        raise UnknownRetrievalMethodError(
            f"Unknown retrieval method {method!r}. Supported methods are: "
            f"{', '.join(m.value for m in RetrievalMethod)}."
        ) from exc


class RetrievalDispatcher:
    """Dispatches retrieval requests across BM25, dense, hybrid, and reranked pipelines."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever | Any | None = None,
        dense_retriever: DenseRetriever | Any | None = None,
        hybrid_retriever: HybridRetriever | Any | None = None,
        reranker: CrossEncoderReranker | Any | None = None,
        *,
        default_top_k: int | None = None,
        default_candidate_k: int = DEFAULT_CANDIDATE_K,
    ) -> None:
        settings = get_settings()
        resolved_top_k = (
            settings.retrieval_top_k if default_top_k is None else default_top_k
        )
        self.default_top_k = _validate_positive_int(resolved_top_k, "default_top_k")
        self.default_candidate_k = _validate_positive_int(
            default_candidate_k, "default_candidate_k"
        )

        self.bm25_retriever = (
            bm25_retriever if bm25_retriever is not None else BM25Retriever()
        )
        self.dense_retriever = (
            dense_retriever if dense_retriever is not None else DenseRetriever()
        )
        self.hybrid_retriever = (
            hybrid_retriever
            if hybrid_retriever is not None
            else HybridRetriever(
                bm25_retriever=self.bm25_retriever,
                dense_retriever=self.dense_retriever,
                default_top_k=self.default_top_k,
                candidate_k=self.default_candidate_k,
            )
        )
        self.reranker = (
            reranker if reranker is not None else CrossEncoderReranker()
        )

    def retrieve(
        self,
        method: RetrievalMethod | str,
        question: str,
        db_session: Session,
        *,
        user_id: uuid.UUID | str | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        doc_id: str | None = None,
        doc_ids: Sequence[str] | None = None,
        query_filter: Any | None = None,
    ) -> list[RetrievedPassage]:
        """Execute a tenant-isolated retrieval strategy for ``user_id``."""
        resolved_method = _normalize_method(method)
        resolved_uid = parse_tenant_user_id(user_id)

        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        normalized_question = question.strip()

        resolved_top_k = self.default_top_k if top_k is None else top_k
        resolved_top_k = _validate_positive_int(resolved_top_k, "top_k")

        resolved_candidate_k = (
            self.default_candidate_k if candidate_k is None else candidate_k
        )
        resolved_candidate_k = _validate_positive_int(
            resolved_candidate_k, "candidate_k"
        )

        normalized_doc_id, normalized_doc_ids = normalize_document_filters(
            doc_id, doc_ids
        )
        resolved_filter = validate_qdrant_filter(query_filter)

        if resolved_method is RetrievalMethod.BM25:
            return self._run_bm25(
                normalized_question,
                db_session=db_session,
                user_id=resolved_uid,
                top_k=resolved_top_k,
                doc_id=normalized_doc_id,
                doc_ids=normalized_doc_ids,
                query_filter=resolved_filter,
            )

        if resolved_method is RetrievalMethod.DENSE:
            return self._run_dense(
                normalized_question,
                db_session=db_session,
                user_id=resolved_uid,
                top_k=resolved_top_k,
                doc_id=normalized_doc_id,
                doc_ids=normalized_doc_ids,
                query_filter=resolved_filter,
            )

        if resolved_method is RetrievalMethod.HYBRID:
            return self._run_hybrid(
                normalized_question,
                db_session=db_session,
                user_id=resolved_uid,
                top_k=resolved_top_k,
                candidate_k=resolved_candidate_k,
                doc_id=normalized_doc_id,
                doc_ids=normalized_doc_ids,
                query_filter=resolved_filter,
            )

        return self._run_hybrid_rerank(
            normalized_question,
            db_session=db_session,
            user_id=resolved_uid,
            top_k=resolved_top_k,
            candidate_k=resolved_candidate_k,
            doc_id=normalized_doc_id,
            doc_ids=normalized_doc_ids,
            query_filter=resolved_filter,
        )

    def retrieve_unrestricted_for_benchmark(
        self,
        method: RetrievalMethod | str,
        question: str,
        db_session: Session,
        *,
        top_k: int | None = None,
        candidate_k: int | None = None,
        doc_id: str | None = None,
        doc_ids: Sequence[str] | None = None,
        trusted_benchmark: bool = True,
    ) -> list[RetrievedPassage]:
        """Explicit trusted internal benchmark retrieval without tenant filtering (CLI only)."""
        if trusted_benchmark is not True:
            raise MissingTenantContextError(
                "retrieve_unrestricted_for_benchmark requires trusted_benchmark=True."
            )
        resolved_method = _normalize_method(method)

        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        normalized_question = question.strip()

        resolved_top_k = _validate_positive_int(
            self.default_top_k if top_k is None else top_k, "top_k"
        )
        resolved_candidate_k = _validate_positive_int(
            self.default_candidate_k if candidate_k is None else candidate_k,
            "candidate_k",
        )

        normalized_doc_id, normalized_doc_ids = normalize_document_filters(
            doc_id, doc_ids
        )

        if resolved_method is RetrievalMethod.BM25:
            try:
                bm25_kwargs: dict[str, Any] = {
                    "top_k": resolved_top_k,
                    "doc_id": normalized_doc_id,
                    "trusted_benchmark": True,
                }
                if normalized_doc_ids is not None:
                    bm25_kwargs["doc_ids"] = list(normalized_doc_ids)
                results = list(
                    self.bm25_retriever.retrieve_unrestricted_for_benchmark(
                        normalized_question,
                        db_session=db_session,
                        **bm25_kwargs,
                    )
                )
                return filter_passages_by_document_selection(
                    results,
                    doc_id=normalized_doc_id,
                    doc_ids=normalized_doc_ids,
                )
            except BM25RetrievalError as exc:
                raise RetrievalDispatcherError(
                    f"BM25 retrieval failed in dispatcher: {exc}"
                ) from exc
            except Exception as exc:
                raise RetrievalDispatcherError(
                    f"Unexpected BM25 failure in dispatcher: {exc}"
                ) from exc

        if resolved_method is RetrievalMethod.DENSE:
            try:
                dense_kwargs: dict[str, Any] = {
                    "top_k": resolved_top_k,
                    "doc_id": normalized_doc_id,
                    "trusted_benchmark": True,
                }
                if normalized_doc_ids is not None:
                    dense_kwargs["doc_ids"] = list(normalized_doc_ids)
                results = list(
                    self.dense_retriever.retrieve_unrestricted_for_benchmark(
                        normalized_question,
                        db_session=db_session,
                        **dense_kwargs,
                    )
                )
                return filter_passages_by_document_selection(
                    results,
                    doc_id=normalized_doc_id,
                    doc_ids=normalized_doc_ids,
                )
            except DenseRetrievalError as exc:
                raise RetrievalDispatcherError(
                    f"Dense retrieval failed in dispatcher: {exc}"
                ) from exc
            except Exception as exc:
                raise RetrievalDispatcherError(
                    f"Unexpected dense failure in dispatcher: {exc}"
                ) from exc

        if resolved_method is RetrievalMethod.HYBRID:
            try:
                hybrid_kwargs: dict[str, Any] = {
                    "top_k": resolved_top_k,
                    "candidate_k": resolved_candidate_k,
                    "doc_id": normalized_doc_id,
                    "trusted_benchmark": True,
                }
                if normalized_doc_ids is not None:
                    hybrid_kwargs["doc_ids"] = list(normalized_doc_ids)
                results = list(
                    self.hybrid_retriever.retrieve_unrestricted_for_benchmark(
                        normalized_question,
                        db_session=db_session,
                        **hybrid_kwargs,
                    )
                )
                return filter_passages_by_document_selection(
                    results,
                    doc_id=normalized_doc_id,
                    doc_ids=normalized_doc_ids,
                )
            except HybridRetrievalError as exc:
                raise RetrievalDispatcherError(
                    f"Hybrid retrieval failed in dispatcher: {exc}"
                ) from exc
            except Exception as exc:
                raise RetrievalDispatcherError(
                    f"Unexpected hybrid failure in dispatcher: {exc}"
                ) from exc

        effective_candidate_k = max(resolved_candidate_k, resolved_top_k)
        try:
            hybrid_kwargs = {
                "top_k": effective_candidate_k,
                "candidate_k": effective_candidate_k,
                "doc_id": normalized_doc_id,
                "trusted_benchmark": True,
            }
            if normalized_doc_ids is not None:
                hybrid_kwargs["doc_ids"] = list(normalized_doc_ids)
            candidates = filter_passages_by_document_selection(
                self.hybrid_retriever.retrieve_unrestricted_for_benchmark(
                    normalized_question,
                    db_session=db_session,
                    **hybrid_kwargs,
                ),
                doc_id=normalized_doc_id,
                doc_ids=normalized_doc_ids,
            )
        except HybridRetrievalError as exc:
            raise RetrievalDispatcherError(
                f"Hybrid stage failed during hybrid_rerank: {exc}"
            ) from exc
        except Exception as exc:
            raise RetrievalDispatcherError(
                f"Unexpected hybrid stage failure during hybrid_rerank: {exc}"
            ) from exc

        if not candidates:
            return []

        try:
            reranked = list(
                self.reranker.rerank(
                    normalized_question,
                    candidates,
                    top_k=resolved_top_k,
                )
            )
            return filter_passages_by_document_selection(
                reranked,
                doc_id=normalized_doc_id,
                doc_ids=normalized_doc_ids,
            )
        except (RerankingError, RerankerConfigurationError) as exc:
            raise RetrievalDispatcherError(
                f"Reranking stage failed during hybrid_rerank: {exc}"
            ) from exc
        except Exception as exc:
            raise RetrievalDispatcherError(
                f"Unexpected reranking failure during hybrid_rerank: {exc}"
            ) from exc

    def _run_bm25(
        self,
        question: str,
        *,
        db_session: Session,
        user_id: uuid.UUID,
        top_k: int,
        doc_id: str | None,
        doc_ids: tuple[str, ...] | None = None,
        query_filter: Any | None = None,
    ) -> list[RetrievedPassage]:
        try:
            bm25_kwargs: dict[str, Any] = {
                "user_id": user_id,
                "top_k": top_k,
                "doc_id": doc_id,
            }
            if doc_ids is not None:
                bm25_kwargs["doc_ids"] = list(doc_ids)
            if query_filter is not None:
                bm25_kwargs["query_filter"] = query_filter
            results = self.bm25_retriever.retrieve(
                question,
                db_session=db_session,
                **bm25_kwargs,
            )
            return filter_passages_by_document_selection(
                results,
                doc_id=doc_id,
                doc_ids=doc_ids,
            )
        except MissingTenantContextError:
            raise
        except BM25RetrievalError as exc:
            raise RetrievalDispatcherError(
                f"BM25 retrieval failed in dispatcher: {exc}"
            ) from exc
        except Exception as exc:
            raise RetrievalDispatcherError(
                f"Unexpected BM25 failure in dispatcher: {exc}"
            ) from exc

    def _run_dense(
        self,
        question: str,
        *,
        db_session: Session,
        user_id: uuid.UUID,
        top_k: int,
        doc_id: str | None,
        doc_ids: tuple[str, ...] | None = None,
        query_filter: Any | None = None,
    ) -> list[RetrievedPassage]:
        try:
            dense_kwargs: dict[str, Any] = {
                "user_id": user_id,
                "top_k": top_k,
                "doc_id": doc_id,
            }
            if doc_ids is not None:
                dense_kwargs["doc_ids"] = list(doc_ids)
            if query_filter is not None:
                dense_kwargs["query_filter"] = query_filter
            results = self.dense_retriever.retrieve(
                question,
                db_session=db_session,
                **dense_kwargs,
            )
            return filter_passages_by_document_selection(
                results,
                doc_id=doc_id,
                doc_ids=doc_ids,
            )
        except MissingTenantContextError:
            raise
        except DenseRetrievalError as exc:
            raise RetrievalDispatcherError(
                f"Dense retrieval failed in dispatcher: {exc}"
            ) from exc
        except Exception as exc:
            raise RetrievalDispatcherError(
                f"Unexpected dense failure in dispatcher: {exc}"
            ) from exc

    def _run_hybrid(
        self,
        question: str,
        *,
        db_session: Session,
        user_id: uuid.UUID,
        top_k: int,
        candidate_k: int,
        doc_id: str | None,
        doc_ids: tuple[str, ...] | None = None,
        query_filter: Any | None = None,
    ) -> list[RetrievedPassage]:
        try:
            hybrid_kwargs: dict[str, Any] = {
                "user_id": user_id,
                "top_k": top_k,
                "candidate_k": candidate_k,
                "doc_id": doc_id,
            }
            if doc_ids is not None:
                hybrid_kwargs["doc_ids"] = list(doc_ids)
            if query_filter is not None:
                hybrid_kwargs["query_filter"] = query_filter
            results = self.hybrid_retriever.retrieve(
                question,
                db_session=db_session,
                **hybrid_kwargs,
            )
            return filter_passages_by_document_selection(
                results,
                doc_id=doc_id,
                doc_ids=doc_ids,
            )
        except MissingTenantContextError:
            raise
        except HybridRetrievalError as exc:
            raise RetrievalDispatcherError(
                f"Hybrid retrieval failed in dispatcher: {exc}"
            ) from exc
        except Exception as exc:
            raise RetrievalDispatcherError(
                f"Unexpected hybrid failure in dispatcher: {exc}"
            ) from exc

    def _run_hybrid_rerank(
        self,
        question: str,
        *,
        db_session: Session,
        user_id: uuid.UUID,
        top_k: int,
        candidate_k: int,
        doc_id: str | None,
        doc_ids: tuple[str, ...] | None = None,
        query_filter: Any | None = None,
    ) -> list[RetrievedPassage]:
        effective_candidate_k = max(candidate_k, top_k)
        try:
            hybrid_kwargs: dict[str, Any] = {
                "user_id": user_id,
                "top_k": effective_candidate_k,
                "candidate_k": effective_candidate_k,
                "doc_id": doc_id,
            }
            if doc_ids is not None:
                hybrid_kwargs["doc_ids"] = list(doc_ids)
            if query_filter is not None:
                hybrid_kwargs["query_filter"] = query_filter
            candidates = filter_passages_by_document_selection(
                self.hybrid_retriever.retrieve(
                    question,
                    db_session=db_session,
                    **hybrid_kwargs,
                ),
                doc_id=doc_id,
                doc_ids=doc_ids,
            )
        except MissingTenantContextError:
            raise
        except HybridRetrievalError as exc:
            raise RetrievalDispatcherError(
                f"Hybrid stage failed during hybrid_rerank: {exc}"
            ) from exc
        except Exception as exc:
            raise RetrievalDispatcherError(
                f"Unexpected hybrid stage failure during hybrid_rerank: {exc}"
            ) from exc

        if not candidates:
            return []

        try:
            reranked = list(
                self.reranker.rerank(
                    question,
                    candidates,
                    top_k=top_k,
                )
            )
            return filter_passages_by_document_selection(
                reranked,
                doc_id=doc_id,
                doc_ids=doc_ids,
            )
        except (RerankingError, RerankerConfigurationError) as exc:
            raise RetrievalDispatcherError(
                f"Reranking stage failed during hybrid_rerank: {exc}"
            ) from exc
        except Exception as exc:
            raise RetrievalDispatcherError(
                f"Unexpected reranking failure during hybrid_rerank: {exc}"
            ) from exc
