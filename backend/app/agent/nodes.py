"""LangGraph node implementations for retrieval, grading, rewriting, and generation."""

import logging
import time
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from sqlalchemy.orm import Session

from app.agent.coverage import check_subtopic_coverage
from app.agent.grader import BaseEvidenceGrader, GradingError
from app.agent.graph import DEFAULT_ABSTENTION_ANSWER
from app.agent.rewriter import BaseQueryRewriter, RewriterError, normalize_query_for_dedup
from app.agent.state import (
    DEFAULT_MAX_ACCUMULATED_EVIDENCE,
    DEFAULT_MAX_RETRIES,
    AgentState,
)
from app.citations.verifier import CitationVerifier
from app.llm.base import BaseLLM
from app.retrieval.dense import RetrievedPassage
from app.retrieval.dispatcher import RetrievalDispatcher
from app.retrieval.tenant import (
    MissingTenantContextError,
    filter_passages_by_document_selection,
    normalize_document_filters,
    parse_tenant_user_id,
)

logger = logging.getLogger(__name__)


class AgentNodeError(RuntimeError):
    """Raised when an unrecoverable runtime failure occurs inside an agent node."""


def _sanitize_log_text(text: str, *, max_len: int = 200) -> str:
    """Normalize and bound text for logs without exposing full prompts or passages."""
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3] + "..."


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


def _resolve_log_context(config: Any) -> str:
    if isinstance(config, dict):
        configurable = config.get("configurable")
        if isinstance(configurable, dict):
            convo_id = configurable.get("conversation_id")
            if convo_id:
                return f"conversation_id={convo_id}"
            req_id = configurable.get("request_id")
            if req_id:
                return f"request_id={req_id}"
    return "conversation_id=none"


def accumulate_passages(
    existing: Sequence[RetrievedPassage],
    current: Sequence[RetrievedPassage],
    *,
    max_passages: int = DEFAULT_MAX_ACCUMULATED_EVIDENCE,
) -> list[RetrievedPassage]:
    """Accumulate distinct passages by ``chunk_id`` while preserving current rank order."""
    if isinstance(max_passages, bool) or not isinstance(max_passages, int) or max_passages <= 0:
        raise ValueError(f"max_passages must be a positive integer, got {max_passages!r}.")

    prior_scores: dict[str, float] = {}
    prior_unique: list[RetrievedPassage] = []
    for item in existing:
        cid = item["chunk_id"]
        score = float(item.get("score", 0.0))
        if cid not in prior_scores:
            prior_scores[cid] = score
            prior_unique.append(dict(item))  # type: ignore[arg-type]
        elif score > prior_scores[cid]:
            prior_scores[cid] = score

    seen_ids: set[str] = set()
    ordered_current: list[RetrievedPassage] = []
    for item in current:
        cid = item["chunk_id"]
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        copy_item: RetrievedPassage = dict(item)  # type: ignore[assignment]
        cur_score = float(copy_item.get("score", 0.0))
        if cid in prior_scores and prior_scores[cid] > cur_score:
            copy_item["score"] = prior_scores[cid]
        ordered_current.append(copy_item)

    remaining_prior = [
        item for item in prior_unique if item["chunk_id"] not in seen_ids
    ]
    remaining_prior.sort(
        key=lambda item: float(item.get("score", 0.0)),
        reverse=True,
    )

    combined = ordered_current + remaining_prior
    return combined[:max_passages]


def _resolve_tenant_user_id(
    state: AgentState,
    config: Any,
) -> uuid.UUID:
    """Resolve and cross-check authenticated user_id from immutable config and state."""
    if not isinstance(config, dict):
        raise MissingTenantContextError(
            "Agent runnable config dictionary with configurable['authenticated_user_id'] is required."
        )
    configurable = config.get("configurable")
    if not isinstance(configurable, dict):
        raise MissingTenantContextError(
            "Agent configurable dictionary with authenticated_user_id is required."
        )
    if (
        "authenticated_user_id" not in configurable
        or configurable.get("authenticated_user_id") is None
    ):
        raise MissingTenantContextError(
            "Authenticated user_id is missing from graph configurable context."
        )
    config_uid = parse_tenant_user_id(configurable.get("authenticated_user_id"))
    state_uid = parse_tenant_user_id(state.get("user_id"))
    if config_uid != state_uid:
        raise MissingTenantContextError(
            "Agent state user_id does not match authenticated request context."
        )
    return config_uid


def _build_retrieve_node(
    dispatcher: RetrievalDispatcher | Any,
    *,
    db_session: Session | Any | None = None,
    max_accumulated_passages: int = DEFAULT_MAX_ACCUMULATED_EVIDENCE,
    timer: Callable[[], float] | None = None,
    trusted_benchmark_unrestricted: bool = False,
) -> Callable[..., dict[str, Any]]:
    """Internal helper creating either user-scoped or benchmark retrieve node."""
    clock = timer or time.perf_counter

    def _retrieve_node(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        session = _resolve_db_session(config, db_session)
        log_ctx = _resolve_log_context(config)
        query = state["current_query"]
        history_before = list(state.get("query_history") or [])
        attempt_num = len(history_before) + 1

        resolved_uid: uuid.UUID | None = None
        if not trusted_benchmark_unrestricted:
            resolved_uid = _resolve_tenant_user_id(state, config)

        normalized_doc_id, normalized_doc_ids = normalize_document_filters(
            state.get("doc_id"),
            state.get("doc_ids"),
        )

        t0 = clock()
        if trusted_benchmark_unrestricted:
            bench_kwargs: dict[str, Any] = {
                "method": state["retrieval_method"],
                "question": query,
                "db_session": session,
                "top_k": state["top_k"],
                "candidate_k": state["candidate_k"],
                "doc_id": normalized_doc_id,
                "trusted_benchmark": True,
            }
            if normalized_doc_ids is not None:
                bench_kwargs["doc_ids"] = list(normalized_doc_ids)
            raw_passages = list(
                dispatcher.retrieve_unrestricted_for_benchmark(**bench_kwargs)
            )
        else:
            assert resolved_uid is not None
            retrieve_kwargs: dict[str, Any] = {
                "method": state["retrieval_method"],
                "question": query,
                "db_session": session,
                "user_id": resolved_uid,
                "top_k": state["top_k"],
                "candidate_k": state["candidate_k"],
                "doc_id": normalized_doc_id,
            }
            if normalized_doc_ids is not None:
                retrieve_kwargs["doc_ids"] = list(normalized_doc_ids)
            raw_passages = list(dispatcher.retrieve(**retrieve_kwargs))
        passages = filter_passages_by_document_selection(
            raw_passages,
            doc_id=normalized_doc_id,
            doc_ids=normalized_doc_ids,
        )
        elapsed_ms = max(0.0, (clock() - t0) * 1000.0)

        pool: dict[str, RetrievedPassage] = dict(
            state.get("retrieved_chunk_pool") or {}
        )
        for item in passages:
            cid = item["chunk_id"]
            if cid not in pool or float(item.get("score", 0.0)) >= float(pool[cid].get("score", 0.0)):
                pool[cid] = item

        accumulated = accumulate_passages(
            state.get("accumulated_passages") or [],
            passages,
            max_passages=max_accumulated_passages,
        )

        history = [*history_before, query]
        logger.info(
            "Agent retrieval completed (%s): attempt=%d query_preview=%r retrieved=%d accumulated=%d pool_total=%d elapsed_ms=%.1f",
            log_ctx,
            attempt_num,
            _sanitize_log_text(query, max_len=120),
            len(passages),
            len(accumulated),
            len(pool),
            elapsed_ms,
        )
        result: dict[str, Any] = {
            "query_history": history,
            "current_passages": passages,
            "accumulated_passages": accumulated,
            "retrieved_chunk_pool": pool,
            "doc_id": normalized_doc_id,
            "doc_ids": (
                list(normalized_doc_ids) if normalized_doc_ids is not None else None
            ),
            # Clear prior grading selection while keeping accumulated_passages for cross-attempt grading.
            "accepted_passages": [],
            "missing_subtopics": [],
            "grade_reason": "",
            "abstained": False,
            "node_latencies_ms": _append_latency(state, "retrieve", elapsed_ms),
        }
        if resolved_uid is not None:
            result["user_id"] = str(resolved_uid)
        return result

    return _retrieve_node


def make_retrieve_node(
    dispatcher: RetrievalDispatcher | Any,
    *,
    db_session: Session | Any | None = None,
    max_accumulated_passages: int = DEFAULT_MAX_ACCUMULATED_EVIDENCE,
    timer: Callable[[], float] | None = None,
) -> Callable[..., dict[str, Any]]:
    """Create the LangGraph ``retrieve`` node delegating strictly with tenant ``user_id``."""
    return _build_retrieve_node(
        dispatcher,
        db_session=db_session,
        max_accumulated_passages=max_accumulated_passages,
        timer=timer,
        trusted_benchmark_unrestricted=False,
    )


def make_benchmark_retrieve_node(
    dispatcher: RetrievalDispatcher | Any,
    *,
    db_session: Session | Any | None = None,
    max_accumulated_passages: int = DEFAULT_MAX_ACCUMULATED_EVIDENCE,
    timer: Callable[[], float] | None = None,
    trusted_benchmark: bool = True,
) -> Callable[..., dict[str, Any]]:
    """Create an explicit benchmark-only retrieve node (never wired for HTTP API routes)."""
    if trusted_benchmark is not True:
        raise MissingTenantContextError(
            "make_benchmark_retrieve_node requires trusted_benchmark=True."
        )
    return _build_retrieve_node(
        dispatcher,
        db_session=db_session,
        max_accumulated_passages=max_accumulated_passages,
        timer=timer,
        trusted_benchmark_unrestricted=True,
    )


def make_grade_node(
    grader: BaseEvidenceGrader,
    *,
    timer: Callable[[], float] | None = None,
) -> Callable[..., dict[str, Any]]:
    """Create the LangGraph ``grade_evidence`` node evaluating accumulated passages."""
    clock = timer or time.perf_counter

    def _grade_node(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        log_ctx = _resolve_log_context(config)
        current_passages = list(state.get("current_passages") or [])
        accumulated_passages = list(state.get("accumulated_passages") or [])
        candidates = accumulated_passages if accumulated_passages else current_passages
        attempt_num = max(1, len(state.get("query_history") or []))
        current_query = state.get("current_query", state.get("original_question", ""))
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", DEFAULT_MAX_RETRIES))

        t0 = clock()

        if not candidates:
            elapsed_ms = max(0.0, (clock() - t0) * 1000.0)
            reason = "No candidate passages were retrieved for the query."
            logger.info(
                "Agent evidence grading (%s): attempt=%d grade=insufficient accepted=0 accepted_chunk_ids=[] accumulated=0 grade_reason=%r",
                log_ctx,
                attempt_num,
                reason,
            )
            return {
                "evidence_grade": "insufficient",
                "grade_reason": reason,
                "accepted_passages": [],
                "missing_subtopics": [],
                "abstained": False,
                "node_latencies_ms": _append_latency(
                    state, "grade_evidence", elapsed_ms
                ),
            }

        try:
            result = grader.grade(state["original_question"], candidates)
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
        except (GradingError, ValueError) as exc:
            elapsed_ms = max(0.0, (clock() - t0) * 1000.0)
            logger.warning(
                "Agent malformed or failed grader output (%s): attempt=%d current=%d accumulated=%d error=%s; forcing safe abstention.",
                log_ctx,
                attempt_num,
                len(current_passages),
                len(candidates),
                exc,
            )
            return {
                "evidence_grade": "insufficient",
                "grade_reason": f"Evidence grading failed: {exc}",
                "accepted_passages": [],
                "missing_subtopics": [],
                "abstained": True,
                "node_latencies_ms": _append_latency(
                    state, "grade_evidence", elapsed_ms
                ),
            }
        except Exception as exc:
            logger.exception(
                "Unexpected internal error in evidence grader (%s): attempt=%d",
                log_ctx,
                attempt_num,
            )
            raise AgentNodeError(
                f"Unexpected internal evidence grading error ({type(exc).__name__}): {exc}"
            ) from exc

        elapsed_ms = max(0.0, (clock() - t0) * 1000.0)

        allowed_set = {
            cid.strip()
            for cid in relevant_ids
            if isinstance(cid, str) and cid.strip()
        }
        selected_passages = [p for p in candidates if p["chunk_id"] in allowed_set]

        if grade == "sufficient" and not selected_passages:
            malformed_reason = (
                "Grader marked evidence sufficient but referenced no valid "
                "chunk_id from accumulated candidate passages."
            )
            logger.warning(
                "Agent malformed grader output (%s): attempt=%d grade=sufficient accepted=0 accepted_chunk_ids=[] accumulated=%d grade_reason=%r",
                log_ctx,
                attempt_num,
                len(candidates),
                malformed_reason,
            )
            return {
                "evidence_grade": "insufficient",
                "grade_reason": malformed_reason,
                "accepted_passages": [],
                "missing_subtopics": [],
                "abstained": True,
                "node_latencies_ms": _append_latency(
                    state, "grade_evidence", elapsed_ms
                ),
            }

        clean_reason = reason.strip()
        coverage = check_subtopic_coverage(state["original_question"], selected_passages)

        out_grade = grade
        out_reason = clean_reason
        out_accepted = selected_passages if grade == "sufficient" else []
        out_missing: list[str] = []

        if coverage["is_multipart"]:
            missing = list(coverage["missing_subtopics"])
            if grade == "sufficient" and not missing:
                out_grade = "sufficient"
                out_accepted = selected_passages
                out_missing = []
            elif missing and selected_passages and (
                grade == "sufficient" or bool(coverage["covered_subtopics"])
            ):
                missing_note = (
                    "Missing coverage for requested subtopics: "
                    + "; ".join(missing)
                    + "."
                )
                if "missing coverage for requested subtopics" not in clean_reason.lower():
                    out_reason = f"{clean_reason} {missing_note}".strip()
                out_missing = missing
                if retry_count < max_retries:
                    out_grade = "insufficient"
                    out_accepted = []
                else:
                    # Retries are exhausted but partial verified evidence exists; generate a qualified answer.
                    out_grade = "sufficient"
                    out_accepted = selected_passages
            elif grade == "insufficient" and not missing and selected_passages:
                # Grader flagged insufficient despite all extracted subtopics matching keywords; keep insufficient.
                out_grade = "insufficient"
                out_accepted = []
                out_missing = []
            else:
                out_grade = "insufficient"
                out_accepted = []
                out_missing = missing

        accepted_ids = [p["chunk_id"] for p in out_accepted]
        logger.info(
            "Agent evidence grading (%s): attempt=%d grade=%s accepted=%d accepted_chunk_ids=%s accumulated=%d retry_count=%d/%d grade_reason=%r",
            log_ctx,
            attempt_num,
            out_grade,
            len(accepted_ids),
            accepted_ids,
            len(candidates),
            retry_count,
            max_retries,
            _sanitize_log_text(out_reason),
        )
        return {
            "evidence_grade": out_grade,
            "grade_reason": out_reason,
            "accepted_passages": out_accepted,
            "missing_subtopics": out_missing,
            "abstained": False,
            "node_latencies_ms": _append_latency(
                state, "grade_evidence", elapsed_ms
            ),
        }

    return _grade_node


def make_rewrite_node(
    rewriter: BaseQueryRewriter,
    *,
    timer: Callable[[], float] | None = None,
) -> Callable[..., dict[str, Any]]:
    """Create the LangGraph ``rewrite_query`` node with retry-cap and duplicate guards."""
    clock = timer or time.perf_counter

    def _rewrite_node(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        log_ctx = _resolve_log_context(config)
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", DEFAULT_MAX_RETRIES))
        history = list(state.get("query_history") or [])
        current_query = state["current_query"]
        grade_reason = state.get("grade_reason") or ""

        if retry_count >= max_retries:
            reason = (
                grade_reason
                or f"Maximum retry limit ({max_retries}) reached before rewrite."
            )
            logger.info(
                "Agent maximum retry limit reached (%s): retry_count=%d max_retries=%d; abstaining with reason=%r",
                log_ctx,
                retry_count,
                max_retries,
                reason,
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
        except (RewriterError, ValueError) as exc:
            elapsed_ms = max(0.0, (clock() - t0) * 1000.0)
            reason = f"Query rewriting failed: {exc}"
            logger.warning(
                "Agent rewrite parsing/execution failed (%s): retry_count=%d/%d query=%r error=%s; abstaining.",
                log_ctx,
                retry_count,
                max_retries,
                current_query,
                exc,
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
        except Exception as exc:
            logger.exception(
                "Unexpected internal error in query rewriter (%s): retry_count=%d/%d query=%r",
                log_ctx,
                retry_count,
                max_retries,
                current_query,
            )
            raise AgentNodeError(
                f"Unexpected internal query rewriting error ({type(exc).__name__}): {exc}"
            ) from exc

        elapsed_ms = max(0.0, (clock() - t0) * 1000.0)

        seen_normalized = {
            normalize_query_for_dedup(q) for q in [*history, current_query]
        }
        if normalize_query_for_dedup(rewritten_clean) in seen_normalized:
            reason = (
                f"Rewriter repeated an earlier search query ({rewritten_clean!r}); "
                "abstaining without duplicate retrieval."
            )
            logger.info(
                "Agent duplicate rewrite detected (%s): retry_count=%d/%d repeated_query=%r; abstaining.",
                log_ctx,
                retry_count,
                max_retries,
                rewritten_clean,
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

        logger.info(
            "Agent query rewritten (%s): next_retry=%d/%d new_query=%r",
            log_ctx,
            retry_count + 1,
            max_retries,
            rewritten_clean,
        )
        rewrite_out: dict[str, Any] = {
            "current_query": rewritten_clean,
            "retry_count": retry_count + 1,
            "accepted_passages": [],
            "abstained": False,
            "doc_id": state.get("doc_id"),
            "doc_ids": (
                list(state["doc_ids"])
                if state.get("doc_ids") is not None
                else None
            ),
            "node_latencies_ms": _append_latency(state, "rewrite_query", elapsed_ms),
        }
        if "user_id" in state and state["user_id"]:
            rewrite_out["user_id"] = state["user_id"]
        return rewrite_out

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
        question_for_llm = state["original_question"]
        missing_subtopics = [
            item.strip()
            for item in (state.get("missing_subtopics") or [])
            if isinstance(item, str) and item.strip()
        ]
        if missing_subtopics:
            missing_summary = "; ".join(missing_subtopics)
            question_for_llm = (
                f"{question_for_llm}\n\n"
                "Evidence coverage note: The supplied passages cover only part of the question "
                f"and do NOT contain verified evidence for: {missing_summary}. "
                "Answer ONLY the subtopics directly supported by the supplied passages with inline citations, "
                "and explicitly state which requested subtopics lack sufficient evidence without inventing facts."
            )

        raw_answer = llm.generate_answer(question_for_llm, accepted)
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
