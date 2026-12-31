"""LangGraph StateGraph topology and routing logic for RetrieveIQ's research agent."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from app.agent.state import DEFAULT_MAX_RETRIES, AgentState

logger = logging.getLogger(__name__)

DEFAULT_ABSTENTION_ANSWER = (
    "Insufficient verified evidence: the retrieved research-paper passages do not "
    "contain enough evidence to answer this question reliably."
)

NodeCallable = Callable[..., dict[str, Any]]


def _unimplemented_node(node_name: str) -> NodeCallable:
    def _raise(_state: AgentState) -> dict[str, Any]:
        raise NotImplementedError(
            f"Agent node '{node_name}' is not configured. Inject a node callable or "
            "complete Stage 2/3 workflow wiring."
        )

    return _raise


def default_abstain_node(state: AgentState) -> dict[str, Any]:
    """Produce a safe abstention response when sufficient evidence is unavailable."""
    reason = state.get("grade_reason") or "Evidence remained insufficient after retrieval."
    retry_count = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_retries", DEFAULT_MAX_RETRIES))
    if retry_count >= max_retries and not state.get("abstained"):
        logger.info(
            "Agent reached maximum retry limit (%d/%d); final abstention reason=%r",
            retry_count,
            max_retries,
            reason,
        )
    else:
        logger.info(
            "Agent final abstention: retry_count=%d/%d reason=%r",
            retry_count,
            max_retries,
            reason,
        )
    return {
        "final_answer": DEFAULT_ABSTENTION_ANSWER,
        "citations": [],
        "abstained": True,
        "verification_report": {
            "is_valid": True,
            "abstained": True,
            "abstain_reason": reason,
            "removed_invalid_citations": [],
            "uncited_answer_flagged": False,
        },
    }


def route_after_grading(
    state: AgentState,
) -> Literal["generate", "rewrite_query", "abstain"]:
    """Route workflow after evidence grading based on sufficiency, failure, and retry budget."""
    if state.get("abstained") is True:
        return "abstain"

    grade = state.get("evidence_grade")
    accepted = state.get("accepted_passages") or []
    retry_count = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_retries", DEFAULT_MAX_RETRIES))

    # Never route to generation unless grader both approved sufficiency AND populated accepted_passages.
    if grade == "sufficient" and accepted:
        return "generate"

    if retry_count < max_retries:
        return "rewrite_query"

    return "abstain"


def route_after_rewrite(state: AgentState) -> Literal["retrieve", "__end__"]:
    """Continue to retrieve, or terminate early if rewriter forced abstention."""
    if state.get("abstained") is True:
        return END
    return "retrieve"


def build_agent_graph(
    *,
    retrieve_node: NodeCallable | None = None,
    grade_node: NodeCallable | None = None,
    rewrite_node: NodeCallable | None = None,
    generate_node: NodeCallable | None = None,
    verify_node: NodeCallable | None = None,
    abstain_node: NodeCallable | None = None,
) -> Any:
    """Compile the LangGraph ``StateGraph`` for RetrieveIQ's evidence-first agent."""
    workflow = StateGraph(AgentState)

    workflow.add_node("retrieve", retrieve_node or _unimplemented_node("retrieve"))
    workflow.add_node(
        "grade_evidence", grade_node or _unimplemented_node("grade_evidence")
    )
    workflow.add_node(
        "rewrite_query", rewrite_node or _unimplemented_node("rewrite_query")
    )
    workflow.add_node("generate", generate_node or _unimplemented_node("generate"))
    workflow.add_node(
        "verify_citations", verify_node or _unimplemented_node("verify_citations")
    )
    workflow.add_node("abstain", abstain_node or default_abstain_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_evidence")
    workflow.add_conditional_edges(
        "grade_evidence",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "abstain": "abstain",
        },
    )
    workflow.add_conditional_edges(
        "rewrite_query",
        route_after_rewrite,
        {
            "retrieve": "retrieve",
            END: END,
        },
    )
    workflow.add_edge("generate", "verify_citations")
    workflow.add_edge("verify_citations", END)
    workflow.add_edge("abstain", END)

    return workflow.compile()


def create_agent_workflow(
    dispatcher: Any,
    *,
    grader: Any | None = None,
    rewriter: Any | None = None,
    llm: Any | None = None,
    verifier: Any | None = None,
    verify_node: NodeCallable | None = None,
    db_session: Any | None = None,
    timer: Callable[[], float] | None = None,
) -> Any:
    """Build a ready-to-invoke tenant-scoped LangGraph research agent."""
    from app.agent.grader import GeminiEvidenceGrader
    from app.agent.nodes import (
        make_generate_node,
        make_grade_node,
        make_retrieve_node,
        make_rewrite_node,
        make_verify_citations_node,
    )
    from app.agent.rewriter import GeminiQueryRewriter
    from app.citations.verifier import CitationVerifier
    from app.llm.gemini import GeminiLLM

    resolved_llm = llm if llm is not None else GeminiLLM()
    resolved_grader = grader if grader is not None else GeminiEvidenceGrader()
    resolved_rewriter = rewriter if rewriter is not None else GeminiQueryRewriter()
    resolved_verifier = verifier if verifier is not None else CitationVerifier()

    return build_agent_graph(
        retrieve_node=make_retrieve_node(
            dispatcher, db_session=db_session, timer=timer
        ),
        grade_node=make_grade_node(resolved_grader, timer=timer),
        rewrite_node=make_rewrite_node(resolved_rewriter, timer=timer),
        generate_node=make_generate_node(resolved_llm, timer=timer),
        verify_node=verify_node
        or make_verify_citations_node(resolved_verifier, timer=timer),
        abstain_node=default_abstain_node,
    )


def create_benchmark_agent_workflow(
    dispatcher: Any,
    *,
    grader: Any | None = None,
    rewriter: Any | None = None,
    llm: Any | None = None,
    verifier: Any | None = None,
    verify_node: NodeCallable | None = None,
    db_session: Any | None = None,
    timer: Callable[[], float] | None = None,
    trusted_benchmark: bool = True,
) -> Any:
    """Build a LangGraph workflow explicitly for trusted CLI benchmark evaluation."""
    from app.agent.grader import GeminiEvidenceGrader
    from app.agent.nodes import (
        make_benchmark_retrieve_node,
        make_generate_node,
        make_grade_node,
        make_rewrite_node,
        make_verify_citations_node,
    )
    from app.agent.rewriter import GeminiQueryRewriter
    from app.citations.verifier import CitationVerifier
    from app.llm.gemini import GeminiLLM
    from app.retrieval.tenant import MissingTenantContextError

    if trusted_benchmark is not True:
        raise MissingTenantContextError(
            "create_benchmark_agent_workflow requires trusted_benchmark=True."
        )

    resolved_llm = llm if llm is not None else GeminiLLM()
    resolved_grader = grader if grader is not None else GeminiEvidenceGrader()
    resolved_rewriter = rewriter if rewriter is not None else GeminiQueryRewriter()
    resolved_verifier = verifier if verifier is not None else CitationVerifier()

    return build_agent_graph(
        retrieve_node=make_benchmark_retrieve_node(
            dispatcher,
            db_session=db_session,
            timer=timer,
            trusted_benchmark=True,
        ),
        grade_node=make_grade_node(resolved_grader, timer=timer),
        rewrite_node=make_rewrite_node(resolved_rewriter, timer=timer),
        generate_node=make_generate_node(resolved_llm, timer=timer),
        verify_node=verify_node
        or make_verify_citations_node(resolved_verifier, timer=timer),
        abstain_node=default_abstain_node,
    )
