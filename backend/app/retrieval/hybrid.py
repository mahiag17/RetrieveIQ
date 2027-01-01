"""Hybrid retrieval combining BM25 keyword search and dense retrieval via RRF."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy.orm import Session

from app.config import get_settings
from app.retrieval.bm25_index import BM25RetrievalError, BM25Retriever
from app.retrieval.dense import DenseRetrievalError, DenseRetriever, RetrievedPassage
from app.retrieval.tenant import (
    MissingTenantContextError,
    filter_passages_by_document_selection,
    normalize_document_filters,
    parse_tenant_user_id,
    validate_qdrant_filter,
)

DEFAULT_CANDIDATE_K = 20
DEFAULT_RRF_K = 60


class HybridRetrievalError(RuntimeError):
    """Raised when BM25 or dense retrieval fails during hybrid search."""


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that a configuration or query parameter is a positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedPassage]],
    *,
    rrf_k: int = DEFAULT_RRF_K,
    top_k: int | None = None,
) -> list[RetrievedPassage]:
    """Merge multiple ranked passage lists using Reciprocal Rank Fusion (RRF).

    For each unique ``chunk_id`` ``d``:

        RRF_score(d) = sum(1 / (k + rank_r(d)))

    where ``rank_r(d)`` is the 1-based position of ``d`` within ranked list ``r``.
    If a list contains duplicate ``chunk_id`` entries, only its highest-ranked
    occurrence in that list contributes to the sum.

    Args:
        ranked_lists: Sequence of ordered ``RetrievedPassage`` result lists.
        rrf_k: Positive RRF smoothing constant ``k`` (default ``60``).
        top_k: Optional maximum number of fused passages to return.

    Returns:
        Deduplicated ``RetrievedPassage`` list ordered by descending RRF score.
    """
    resolved_rrf_k = _validate_positive_int(rrf_k, "rrf_k")
    resolved_top_k = (
        _validate_positive_int(top_k, "top_k") if top_k is not None else None
    )

    scores: dict[str, float] = {}
    passages_by_id: dict[str, RetrievedPassage] = {}
    best_rank_by_id: dict[str, int] = {}
    first_seen_by_id: dict[str, int] = {}
    seen_counter = 0

    for ranked_list in ranked_lists:
        seen_in_list: set[str] = set()
        effective_rank = 0
        for passage in ranked_list:
            chunk_id = passage.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(f"Passage has invalid chunk_id: {chunk_id!r}.")
            normalized_id = chunk_id.strip()
            if normalized_id in seen_in_list:
                continue

            seen_in_list.add(normalized_id)
            effective_rank += 1
            contribution = 1.0 / (resolved_rrf_k + effective_rank)
            scores[normalized_id] = scores.get(normalized_id, 0.0) + contribution

            if normalized_id not in passages_by_id:
                passages_by_id[normalized_id] = {
                    "chunk_id": normalized_id,
                    "doc_id": passage["doc_id"],
                    "document_title": passage["document_title"],
                    "page": int(passage["page"]),
                    "text": passage["text"],
                    "score": 0.0,
                }
                best_rank_by_id[normalized_id] = effective_rank
                first_seen_by_id[normalized_id] = seen_counter
                seen_counter += 1
            elif effective_rank < best_rank_by_id[normalized_id]:
                best_rank_by_id[normalized_id] = effective_rank

    ordered_ids = sorted(
        scores.keys(),
        key=lambda cid: (-scores[cid], best_rank_by_id[cid], first_seen_by_id[cid]),
    )
    if resolved_top_k is not None:
        ordered_ids = ordered_ids[:resolved_top_k]

    fused: list[RetrievedPassage] = []
    for cid in ordered_ids:
        base = passages_by_id[cid]
        fused.append(
            {
                "chunk_id": base["chunk_id"],
                "doc_id": base["doc_id"],
                "document_title": base["document_title"],
                "page": base["page"],
                "text": base["text"],
                "score": float(scores[cid]),
            }
        )
    return fused


class HybridRetriever:
    """Combines BM25 keyword retrieval and dense vector retrieval with RRF."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever | Any | None = None,
        dense_retriever: DenseRetriever | Any | None = None,
        *,
        default_top_k: int | None = None,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        settings = get_settings()
        resolved_top_k = (
            settings.retrieval_top_k if default_top_k is None else default_top_k
        )
        self.default_top_k = _validate_positive_int(resolved_top_k, "default_top_k")
        self.candidate_k = _validate_positive_int(candidate_k, "candidate_k")
        self.rrf_k = _validate_positive_int(rrf_k, "rrf_k")

        self.bm25_retriever = (
            bm25_retriever if bm25_retriever is not None else BM25Retriever()
        )
        self.dense_retriever = (
            dense_retriever if dense_retriever is not None else DenseRetriever()
        )

    def retrieve(
        self,
        question: str,
        db_session: Session,
        *,
        user_id: uuid.UUID | str | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        rrf_k: int | None = None,
        doc_id: str | None = None,
        doc_ids: Sequence[str] | None = None,
        query_filter: Any | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve and fuse tenant-isolated passages from BM25 and dense retrieval."""
        resolved_uid = parse_tenant_user_id(user_id)

        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        normalized_question = question.strip()

        resolved_top_k = self.default_top_k if top_k is None else top_k
        resolved_top_k = _validate_positive_int(resolved_top_k, "top_k")

        resolved_candidate_k = (
            self.candidate_k if candidate_k is None else candidate_k
        )
        resolved_candidate_k = _validate_positive_int(
            resolved_candidate_k, "candidate_k"
        )

        resolved_rrf_k = self.rrf_k if rrf_k is None else rrf_k
        resolved_rrf_k = _validate_positive_int(resolved_rrf_k, "rrf_k")

        normalized_doc_id, normalized_doc_ids = normalize_document_filters(
            doc_id, doc_ids
        )
        resolved_filter = validate_qdrant_filter(query_filter)

        try:
            bm25_kwargs: dict[str, Any] = {
                "user_id": resolved_uid,
                "top_k": resolved_candidate_k,
                "doc_id": normalized_doc_id,
            }
            if normalized_doc_ids is not None:
                bm25_kwargs["doc_ids"] = list(normalized_doc_ids)
            if resolved_filter is not None:
                bm25_kwargs["query_filter"] = resolved_filter
            bm25_results = self.bm25_retriever.retrieve(
                normalized_question,
                db_session=db_session,
                **bm25_kwargs,
            )
        except MissingTenantContextError:
            raise
        except BM25RetrievalError as exc:
            raise HybridRetrievalError(
                f"BM25 retrieval failed during hybrid search: {exc}"
            ) from exc
        except Exception as exc:
            raise HybridRetrievalError(
                f"Unexpected BM25 retrieval failure during hybrid search: {exc}"
            ) from exc

        try:
            dense_kwargs: dict[str, Any] = {
                "user_id": resolved_uid,
                "top_k": resolved_candidate_k,
                "doc_id": normalized_doc_id,
            }
            if normalized_doc_ids is not None:
                dense_kwargs["doc_ids"] = list(normalized_doc_ids)
            if resolved_filter is not None:
                dense_kwargs["query_filter"] = resolved_filter
            dense_results = self.dense_retriever.retrieve(
                normalized_question,
                db_session=db_session,
                **dense_kwargs,
            )
        except MissingTenantContextError:
            raise
        except DenseRetrievalError as exc:
            raise HybridRetrievalError(
                f"Dense retrieval failed during hybrid search: {exc}"
            ) from exc
        except Exception as exc:
            raise HybridRetrievalError(
                f"Unexpected dense retrieval failure during hybrid search: {exc}"
            ) from exc

        bm25_results = filter_passages_by_document_selection(
            bm25_results,
            doc_id=normalized_doc_id,
            doc_ids=normalized_doc_ids,
        )
        dense_results = filter_passages_by_document_selection(
            dense_results,
            doc_id=normalized_doc_id,
            doc_ids=normalized_doc_ids,
        )

        if not bm25_results and not dense_results:
            return []

        return reciprocal_rank_fusion(
            [bm25_results, dense_results],
            rrf_k=resolved_rrf_k,
            top_k=resolved_top_k,
        )

    def retrieve_unrestricted_for_benchmark(
        self,
        question: str,
        db_session: Session,
        *,
        top_k: int | None = None,
        candidate_k: int | None = None,
        rrf_k: int | None = None,
        doc_id: str | None = None,
        doc_ids: Sequence[str] | None = None,
        trusted_benchmark: bool = True,
    ) -> list[RetrievedPassage]:
        """Explicit internal benchmark hybrid retrieval without tenant filtering (CLI only)."""
        if trusted_benchmark is not True:
            raise MissingTenantContextError(
                "retrieve_unrestricted_for_benchmark requires trusted_benchmark=True."
            )
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        normalized_question = question.strip()

        resolved_top_k = _validate_positive_int(
            self.default_top_k if top_k is None else top_k, "top_k"
        )
        resolved_candidate_k = _validate_positive_int(
            self.candidate_k if candidate_k is None else candidate_k, "candidate_k"
        )
        resolved_rrf_k = _validate_positive_int(
            self.rrf_k if rrf_k is None else rrf_k, "rrf_k"
        )

        normalized_doc_id, normalized_doc_ids = normalize_document_filters(
            doc_id, doc_ids
        )

        try:
            bm25_kwargs: dict[str, Any] = {
                "top_k": resolved_candidate_k,
                "doc_id": normalized_doc_id,
                "trusted_benchmark": True,
            }
            if normalized_doc_ids is not None:
                bm25_kwargs["doc_ids"] = list(normalized_doc_ids)
            bm25_results = self.bm25_retriever.retrieve_unrestricted_for_benchmark(
                normalized_question,
                db_session=db_session,
                **bm25_kwargs,
            )
        except BM25RetrievalError as exc:
            raise HybridRetrievalError(
                f"BM25 retrieval failed during hybrid search: {exc}"
            ) from exc
        except Exception as exc:
            raise HybridRetrievalError(
                f"Unexpected BM25 retrieval failure during hybrid search: {exc}"
            ) from exc

        try:
            dense_kwargs: dict[str, Any] = {
                "top_k": resolved_candidate_k,
                "doc_id": normalized_doc_id,
                "trusted_benchmark": True,
            }
            if normalized_doc_ids is not None:
                dense_kwargs["doc_ids"] = list(normalized_doc_ids)
            dense_results = self.dense_retriever.retrieve_unrestricted_for_benchmark(
                normalized_question,
                db_session=db_session,
                **dense_kwargs,
            )
        except DenseRetrievalError as exc:
            raise HybridRetrievalError(
                f"Dense retrieval failed during hybrid search: {exc}"
            ) from exc
        except Exception as exc:
            raise HybridRetrievalError(
                f"Unexpected dense retrieval failure during hybrid search: {exc}"
            ) from exc

        bm25_results = filter_passages_by_document_selection(
            bm25_results,
            doc_id=normalized_doc_id,
            doc_ids=normalized_doc_ids,
        )
        dense_results = filter_passages_by_document_selection(
            dense_results,
            doc_id=normalized_doc_id,
            doc_ids=normalized_doc_ids,
        )

        if not bm25_results and not dense_results:
            return []

        return reciprocal_rank_fusion(
            [bm25_results, dense_results],
            rrf_k=resolved_rrf_k,
            top_k=resolved_top_k,
        )
