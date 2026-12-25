"""LangGraph node implementations for retrieval, grading, rewriting, and generation."""

import time
from collections.abc import Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from sqlalchemy.orm import Session

from app.agent.grader import BaseEvidenceGrader
from app.agent.graph import DEFAULT_ABSTENTION_ANSWER
from app.agent.rewriter import BaseQueryRewriter, normalize_query_for_dedup
from app.agent.state import DEFAULT_MAX_RETRIES, AgentState
from app.citations.verifier import CitationVerifier
from app.llm.base import BaseLLM
from app.retrieval.dense import RetrievedPassage
from app.retrieval.dispatcher import RetrievalDispatcher


class AgentNodeError(RuntimeError):
    """Raised when an unrecoverable runtime failure occurs inside an agent node."""


def _append_latency(
    state: AgentState,
    node_name: str,
    elapsed_ms: float,
) -> dict[str, list[float]]:
    existing = {
        key: list(values)
        for key, values in (state.get("node_latencies_ms") or {}).items()
    }
    existing.setdefault(node_name, []).append(elapsed_ms)
    return existing


def _resolve_db_session(
    config: Any,
    fallback_session: Session | Any | None,
) -> Session | Any:
    if isinstance(config, dict):
        configurable = config.get("configurable")
        if isinstance(configurable, dict) and configurable.get("db_session") is not None:
            return configurable["db_session"]
    if fallback_session is not None:
        return fallback_session
    raise AgentNodeError(
        "db_session is required for retrieval (pass via graph config['configurable']['db_session'])."
    )


def make_retrieve_node(
    dispatcher: RetrievalDispatcher | Any,
    *,
    db_session: Session | Any | None = None,
    timer: Callable[[], float] | None = None,
) -> Callable[..., dict[str, Any]]:
    """Create the LangGraph ``retrieve`` node delegating to ``RetrievalDispatcher``."""
    clock = timer or time.perf_counter

    def _retrieve_node(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        session = _resolve_db_session(config, db_session)
        query = state["current_query"]

        t0 = clock()
        passages = list(
            dispatcher.retrieve(
                method=state["retrieval_method"],
                question=query,
                db_session=session,
                top_k=state["top_k"],
                candidate_k=state["candidate_k"],
                doc_id=state.get("doc_id"),
            )
        )
        elapsed_ms = max(0.0, (clock() - t0) * 1000.0)

        pool: dict[str, RetrievedPassage] = dict(
            state.get("retrieved_chunk_pool") or {}
        )
        for item in passages:
            pool[item["chunk_id"]] = item

        history = [*list(state.get("query_history") or []), query]
        return {
            "query_history": history,
            "current_passages": passages,
            "retrieved_chunk_pool": pool,
            # Clear prior grading state for every fresh retrieval attempt.
            "accepted_passages": [],
            "grade_reason": "",
            "abstained": False,
            "node_latencies_ms": _append_latency(state, "retrieve", elapsed_ms),
        }

    return _retrieve_node


def make_grade_node(
    grader: BaseEvidenceGrader,
    *,
    timer: Callable[[], float] | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create the LangGraph ``grade_evidence`` node approving ``accepted_passages``."""
    clock = timer or time.perf_counter

    def _grade_node(state: AgentState) -> dict[str, Any]:
        current_passages = list(state.get("current_passages") or [])
        t0 = clock()

        if not current_passages:
            elapsed_ms = max(0.0, (clock() - t0) * 1000.0)
            return {
                "evidence_grade": "insufficient",
                "grade_reason": "No passages were retrieved for the current query.",
                "accepted_passages": [],
                "abstained": False,
                "node_latencies_ms": _append_latency(
                    state, "grade_evidence", elapsed_ms
                ),
            }

        try:
            result = grader.grade(state["original_question"], current_passages)
            if not isinstance(result, dict):
                raise ValueError("Grader returned non-dictionary result.")
            grade = result.get("grade")
            reason = result.get("reason")
            relevant_ids = result.get("relevant_chunk_ids")
            if grade not in ("sufficient", "insufficient"):
                raise ValueError(f"Invalid grader grade: {grade!r}.")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("Grader returned empty reason.")
            if not isinstance(relevant_ids, list):
                raise ValueError("Grader returned invalid relevant_chunk_ids.")
        except Exception as exc:
            elapsed_ms = max(0.0, (clock() - t0) * 1000.0)
            # Grading failure must never be treated as sufficient; force safe abstention.
            return {
                "evidence_grade": "insufficient",
                "grade_reason": f"Evidence grading failed: {exc}",
                "accepted_passages": [],
                "abstained": True,
                "node_latencies_ms": _append_latency(
                    state, "grade_evidence", elapsed_ms
                ),
            }

        elapsed_ms = max(0.0, (clock() - t0) * 1000.0)

        if grade == "sufficient":
            allowed_set = {
                cid.strip()
                for cid in relevant_ids
                if isinstance(cid, str) and cid.strip()
            }
            accepted = [
                p for p in current_passages if p["chunk_id"] in allowed_set
            ]
            if not accepted:
                return {
                    "evidence_grade": "insufficient",
                    "grade_reason": (
                        "Grader marked evidence sufficient but referenced no valid "
                        "chunk_id from current_passages."
                    ),
                    "accepted_passages": [],
                    "abstained": True,
                    "node_latencies_ms": _append_latency(
                        state, "grade_evidence", elapsed_ms
                    ),
                }
            return {
                "evidence_grade": "sufficient",
                "grade_reason": reason.strip(),
                "accepted_passages": accepted,
                "abstained": False,
                "node_latencies_ms": _append_latency(
                    state, "grade_evidence", elapsed_ms
                ),
            }

        return {
            "evidence_grade": "insufficient",
            "grade_reason": reason.strip(),
            "accepted_passages": [],
            "abstained": False,
            "node_latencies_ms": _append_latency(state, "grade_evidence", elapsed_ms),
        }

    return _grade_node


def make_rewrite_node(
    rewriter: BaseQueryRewriter,
    *,
    timer: Callable[[], float] | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create the LangGraph ``rewrite_query`` node with retry-cap and duplicate guards."""
    clock = timer or time.perf_counter

    def _rewrite_node(state: AgentState) -> dict[str, Any]:
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", DEFAULT_MAX_RETRIES))
        history = list(state.get("query_history") or [])
        current_query = state["current_query"]
        grade_reason = state.get("grade_reason") or ""

        if retry_count >= max_retries:
            return {
                "accepted_passages": [],
                "abstained": True,
                "final_answer": DEFAULT_ABSTENTION_ANSWER,
                "citations": [],
                "grade_reason": (
                    grade_reason
                    or f"Maximum retry limit ({max_retries}) reached before rewrite."
                ),
                "verification_report": {
                    "is_valid": True,
                    "abstained": True,
                    "abstain_reason": f"Retry limit ({max_retries}) reached.",
                    "removed_invalid_citations": [],
                    "uncited_answer_flagged": False,
                },
            }

        t0 = clock()
        try:
            rewritten = rewriter.rewrite(
                original_question=state["original_question"],
                current_query=current_query,
                query_history=history,
                grade_reason=grade_reason,
            )
            if not isinstance(rewritten, str) or not rewritten.strip():
                raise ValueError("Rewriter returned an empty query.")
            rewritten_clean = rewritten.strip()
        except Exception as exc:
            elapsed_ms = max(0.0, (clock() - t0) * 1000.0)
            reason = f"Query rewriting failed: {exc}"
            return {
                "accepted_passages": [],
                "abstained": True,
                "final_answer": DEFAULT_ABSTENTION_ANSWER,
                "citations": [],
                "grade_reason": reason,
                "verification_report": {
                    "is_valid": True,
                    "abstained": True,
                    "abstain_reason": reason,
                    "removed_invalid_citations": [],
                    "uncited_answer_flagged": False,
                },
                "node_latencies_ms": _append_latency(
                    state, "rewrite_query", elapsed_ms
                ),
            }

        elapsed_ms = max(0.0, (clock() - t0) * 1000.0)

        seen_normalized = {
            normalize_query_for_dedup(q) for q in [*history, current_query]
        }
        if normalize_query_for_dedup(rewritten_clean) in seen_normalized:
            reason = (
                f"Rewriter repeated an earlier search query ({rewritten_clean!r}); "
                "abstaining without duplicate retrieval."
            )
            return {
                "accepted_passages": [],
                "abstained": True,
                "final_answer": DEFAULT_ABSTENTION_ANSWER,
                "citations": [],
                "grade_reason": reason,
                "verification_report": {
                    "is_valid": True,
                    "abstained": True,
                    "abstain_reason": reason,
                    "removed_invalid_citations": [],
                    "uncited_answer_flagged": False,
                },
                "node_latencies_ms": _append_latency(
                    state, "rewrite_query", elapsed_ms
                ),
            }

        return {
            "current_query": rewritten_clean,
            "retry_count": retry_count + 1,
            "accepted_passages": [],
            "abstained": False,
            "node_latencies_ms": _append_latency(state, "rewrite_query", elapsed_ms),
        }

    return _rewrite_node


def make_generate_node(
    llm: BaseLLM,
    *,
    timer: Callable[[], float] | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create the LangGraph ``generate`` node restricted strictly to ``accepted_passages``."""
    clock = timer or time.perf_counter

    def _generate_node(state: AgentState) -> dict[str, Any]:
        accepted = list(state.get("accepted_passages") or [])
        if not accepted:
            return {
                "raw_answer": DEFAULT_ABSTENTION_ANSWER,
                "final_answer": DEFAULT_ABSTENTION_ANSWER,
                "citations": [],
                "abstained": True,
            }

        t0 = clock()
        raw_answer = llm.generate_answer(state["original_question"], accepted)
        elapsed_ms = max(0.0, (clock() - t0) * 1000.0)
        return {
            "raw_answer": raw_answer,
            "node_latencies_ms": _append_latency(state, "generate", elapsed_ms),
        }

    return _generate_node


def make_verify_citations_node(
    verifier: CitationVerifier | Any | None = None,
    *,
    timer: Callable[[], float] | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create the LangGraph ``verify_citations`` node backed by ``CitationVerifier``."""
    resolved_verifier = verifier if verifier is not None else CitationVerifier()
    clock = timer or time.perf_counter

    def _verify_node(state: AgentState) -> dict[str, Any]:
        accepted = list(state.get("accepted_passages") or [])
        pool = dict(state.get("retrieved_chunk_pool") or {})
        raw_answer = state.get("raw_answer", "")

        t0 = clock()
        result = resolved_verifier.verify(
            raw_answer,
            supplied_passages=accepted,
            retrieved_chunk_pool=pool,
        )
        elapsed_ms = max(0.0, (clock() - t0) * 1000.0)

        llm_abstained = bool(
            result.get("diagnostics", {}).get("llm_abstained", False)
        )
        abstained = bool(result["abstained_by_verifier"] or llm_abstained)

        report = {
            "is_valid": bool(result["is_valid"]),
            "provenance_valid": bool(result["provenance_valid"]),
            "removed_invalid_citations": list(result["removed_invalid_citations"]),
            "uncited_answer_flagged": bool(result["uncited_answer_flagged"]),
            "abstained_by_verifier": bool(result["abstained_by_verifier"]),
            "semantic_faithfulness_checked": bool(
                result["semantic_faithfulness_checked"]
            ),
            "diagnostics": dict(result["diagnostics"]),
        }

        return {
            "final_answer": result["verified_answer"],
            "citations": list(result["citations"]),
            "verification_report": report,
            "abstained": abstained,
            "node_latencies_ms": _append_latency(
                state, "verify_citations", elapsed_ms
            ),
        }

    return _verify_node
