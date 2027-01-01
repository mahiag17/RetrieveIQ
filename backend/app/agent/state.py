"""LangGraph state schema and initialization helpers for RetrieveIQ Phase 7 agent."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any, Literal, TypedDict

from app.config import get_settings
from app.retrieval.dense import RetrievedPassage
from app.retrieval.dispatcher import RetrievalMethod
from app.retrieval.tenant import (
    MissingTenantContextError,
    normalize_document_filters,
    parse_tenant_user_id,
)

DEFAULT_MAX_RETRIES = 2
DEFAULT_AGENT_METHOD = RetrievalMethod.HYBRID_RERANK.value
DEFAULT_AGENT_TOP_K = 10
DEFAULT_AGENT_CANDIDATE_K = 40
DEFAULT_MAX_ACCUMULATED_EVIDENCE = 24

EvidenceGrade = Literal["sufficient", "insufficient"]


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


class AgentState(TypedDict, total=False):
    """State passed between RetrieveIQ LangGraph workflow nodes."""

    user_id: str
    original_question: str
    current_query: str
    doc_id: str | None
    doc_ids: list[str] | None
    retrieval_method: str
    top_k: int
    candidate_k: int
    retry_count: int
    max_retries: int
    query_history: list[str]

    # Distinct evidence-tracking state fields:
    current_passages: list[RetrievedPassage]
    accumulated_passages: list[RetrievedPassage]
    retrieved_chunk_pool: dict[str, RetrievedPassage]
    accepted_passages: list[RetrievedPassage]

    evidence_grade: EvidenceGrade
    grade_reason: str
    missing_subtopics: list[str]

    raw_answer: str
    final_answer: str
    citations: list[dict[str, Any]]
    verification_report: dict[str, Any]
    abstained: bool
    node_latencies_ms: dict[str, list[float]]


def _build_base_state(
    question: str,
    *,
    doc_id: str | None = None,
    doc_ids: Sequence[str] | None = None,
    retrieval_method: RetrievalMethod | str = DEFAULT_AGENT_METHOD,
    top_k: int | None = None,
    candidate_k: int = DEFAULT_AGENT_CANDIDATE_K,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> AgentState:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    normalized_question = question.strip()

    normalized_doc_id, normalized_doc_ids = normalize_document_filters(
        doc_id, doc_ids
    )

    if isinstance(retrieval_method, RetrievalMethod):
        method_str = retrieval_method.value
    elif isinstance(retrieval_method, str) and retrieval_method.strip():
        method_str = retrieval_method.strip().lower()
    else:
        raise ValueError(f"Invalid retrieval_method: {retrieval_method!r}.")

    max_top_k = max(1, int(get_settings().retrieval_max_top_k))
    if top_k is None:
        resolved_top_k = min(DEFAULT_AGENT_TOP_K, max_top_k)
    else:
        resolved_top_k = _validate_positive_int(top_k, "top_k")
        if resolved_top_k > max_top_k:
            raise ValueError(
                f"top_k ({resolved_top_k}) cannot exceed configured retrieval_max_top_k ({max_top_k})."
            )
    resolved_candidate_k = _validate_positive_int(candidate_k, "candidate_k")
    resolved_max_retries = _validate_non_negative_int(max_retries, "max_retries")

    return {
        "original_question": normalized_question,
        "current_query": normalized_question,
        "doc_id": normalized_doc_id,
        "doc_ids": list(normalized_doc_ids) if normalized_doc_ids is not None else None,
        "retrieval_method": method_str,
        "top_k": resolved_top_k,
        "candidate_k": resolved_candidate_k,
        "retry_count": 0,
        "max_retries": resolved_max_retries,
        "query_history": [],
        "current_passages": [],
        "accumulated_passages": [],
        "retrieved_chunk_pool": {},
        "accepted_passages": [],
        "evidence_grade": "insufficient",
        "grade_reason": "",
        "missing_subtopics": [],
        "raw_answer": "",
        "final_answer": "",
        "citations": [],
        "verification_report": {},
        "abstained": False,
        "node_latencies_ms": {},
    }


def create_initial_state(
    question: str,
    *,
    user_id: uuid.UUID | str | None = None,
    doc_id: str | None = None,
    doc_ids: Sequence[str] | None = None,
    retrieval_method: RetrievalMethod | str = DEFAULT_AGENT_METHOD,
    top_k: int | None = None,
    candidate_k: int = DEFAULT_AGENT_CANDIDATE_K,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> AgentState:
    """Validate inputs and construct tenant-scoped initial ``AgentState``."""
    resolved_uid = parse_tenant_user_id(user_id)
    state = _build_base_state(
        question,
        doc_id=doc_id,
        doc_ids=doc_ids,
        retrieval_method=retrieval_method,
        top_k=top_k,
        candidate_k=candidate_k,
        max_retries=max_retries,
    )
    state["user_id"] = str(resolved_uid)
    return state


def create_benchmark_initial_state(
    question: str,
    *,
    doc_id: str | None = None,
    doc_ids: Sequence[str] | None = None,
    retrieval_method: RetrievalMethod | str = DEFAULT_AGENT_METHOD,
    top_k: int | None = None,
    candidate_k: int = DEFAULT_AGENT_CANDIDATE_K,
    max_retries: int = DEFAULT_MAX_RETRIES,
    trusted_benchmark: bool = True,
) -> AgentState:
    """Construct initial ``AgentState`` explicitly for trusted benchmark CLI evaluation."""
    if trusted_benchmark is not True:
        raise MissingTenantContextError(
            "create_benchmark_initial_state requires trusted_benchmark=True."
        )
    return _build_base_state(
        question,
        doc_id=doc_id,
        doc_ids=doc_ids,
        retrieval_method=retrieval_method,
        top_k=top_k,
        candidate_k=candidate_k,
        max_retries=max_retries,
    )
