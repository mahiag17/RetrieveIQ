"""Offline Stage 1 unit tests for LangGraph AgentState schema and graph routing."""

from __future__ import annotations

import sys
import unittest
import uuid
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent import (  # noqa: E402
    DEFAULT_ABSTENTION_ANSWER,
    DEFAULT_AGENT_CANDIDATE_K,
    DEFAULT_AGENT_METHOD,
    DEFAULT_AGENT_TOP_K,
    DEFAULT_MAX_ACCUMULATED_EVIDENCE,
    DEFAULT_MAX_RETRIES,
    build_agent_graph,
    create_initial_state,
    route_after_grading,
    route_after_rewrite,
)
from app.retrieval.hybrid import DEFAULT_CANDIDATE_K  # noqa: E402


def _passage(cid: str, doc_id: str = "dpr", page: int = 3, score: float = 2.0) -> dict[str, Any]:
    return {
        "chunk_id": cid,
        "doc_id": doc_id,
        "document_title": f"Paper {doc_id}",
        "page": page,
        "text": f"Passage content for {cid}.",
        "score": score,
    }


class TestAgentStateAndGraph(unittest.TestCase):
    def setUp(self) -> None:
        self.user_id = uuid.uuid4()

    def test_create_initial_state_defaults_and_validation(self) -> None:
        state = create_initial_state("  What is LoRA?  ", user_id=self.user_id, doc_id=" lora ")
        self.assertEqual(state["user_id"], str(self.user_id))
        self.assertEqual(state["original_question"], "What is LoRA?")
        self.assertEqual(state["current_query"], "What is LoRA?")
        self.assertEqual(state["doc_id"], "lora")
        self.assertEqual(state["retrieval_method"], DEFAULT_AGENT_METHOD)
        self.assertEqual(DEFAULT_AGENT_TOP_K, 10)
        self.assertEqual(state["top_k"], 10)
        self.assertEqual(DEFAULT_AGENT_CANDIDATE_K, 40)
        self.assertEqual(state["candidate_k"], 40)
        self.assertEqual(DEFAULT_MAX_ACCUMULATED_EVIDENCE, 24)
        self.assertEqual(DEFAULT_CANDIDATE_K, 20)
        self.assertEqual(state["retry_count"], 0)
        self.assertEqual(state["max_retries"], DEFAULT_MAX_RETRIES)
        self.assertEqual(state["missing_subtopics"], [])
        self.assertEqual(state["current_passages"], [])
        self.assertEqual(state["accumulated_passages"], [])
        self.assertEqual(state["retrieved_chunk_pool"], {})
        self.assertEqual(state["accepted_passages"], [])
        self.assertFalse(state["abstained"])

        from unittest.mock import patch
        from types import SimpleNamespace

        with patch(
            "app.agent.state.get_settings",
            return_value=SimpleNamespace(retrieval_max_top_k=4),
        ):
            capped = create_initial_state("What is LoRA?", user_id=self.user_id)
            self.assertEqual(capped["top_k"], 4)
            with self.assertRaises(ValueError):
                create_initial_state("What is LoRA?", user_id=self.user_id, top_k=5)

        for bad_q in ("", "   ", None):
            with self.assertRaises(ValueError):
                create_initial_state(bad_q, user_id=self.user_id)  # type: ignore[arg-type]

        for bad_int in (0, -1, True, "5"):
            with self.assertRaises(ValueError):
                create_initial_state("q", user_id=self.user_id, top_k=bad_int)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                create_initial_state("q", user_id=self.user_id, candidate_k=bad_int)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            create_initial_state("q", user_id=self.user_id, max_retries=-1)
        with self.assertRaises(ValueError):
            create_initial_state("q", user_id=self.user_id, max_retries=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            create_initial_state("q", user_id=self.user_id, doc_id="  ")

    def test_graph_happy_path_keeps_passage_fields_distinct(self) -> None:
        trace: list[str] = []
        seen_in_generate: list[list[dict[str, Any]]] = []

        def fake_retrieve(state: dict[str, Any]) -> dict[str, Any]:
            trace.append("retrieve")
            p_good = _passage("c_good", score=5.0)
            p_noise = _passage("c_noise", score=-0.5)
            pool = dict(state["retrieved_chunk_pool"])
            for p in (p_good, p_noise):
                pool[p["chunk_id"]] = p
            return {
                "query_history": [*state["query_history"], state["current_query"]],
                "current_passages": [p_good, p_noise],
                "retrieved_chunk_pool": pool,
            }

        def fake_grade(state: dict[str, Any]) -> dict[str, Any]:
            trace.append("grade_evidence")
            # Approve only c_good while leaving c_noise in current_passages/pool.
            accepted = [p for p in state["current_passages"] if p["chunk_id"] == "c_good"]
            return {
                "evidence_grade": "sufficient",
                "grade_reason": "c_good directly answers question",
                "accepted_passages": accepted,
            }

        def fake_generate(state: dict[str, Any]) -> dict[str, Any]:
            trace.append("generate")
            seen_in_generate.append(list(state["accepted_passages"]))
            return {"raw_answer": "LoRA uses low-rank updates [1]."}

        def fake_verify(state: dict[str, Any]) -> dict[str, Any]:
            trace.append("verify_citations")
            return {
                "final_answer": state["raw_answer"],
                "citations": [{"citation_number": 1, "chunk_id": "c_good"}],
                "verification_report": {"is_valid": True},
            }

        graph = build_agent_graph(
            retrieve_node=fake_retrieve,
            grade_node=fake_grade,
            rewrite_node=lambda _s: {"abstained": True},
            generate_node=fake_generate,
            verify_node=fake_verify,
        )

        final_state = graph.invoke(create_initial_state("What is LoRA?", user_id=self.user_id))
        self.assertEqual(trace, ["retrieve", "grade_evidence", "generate", "verify_citations"])
        self.assertEqual(len(final_state["current_passages"]), 2)
        self.assertEqual(set(final_state["retrieved_chunk_pool"].keys()), {"c_good", "c_noise"})
        self.assertEqual([p["chunk_id"] for p in final_state["accepted_passages"]], ["c_good"])
        self.assertEqual([p["chunk_id"] for p in seen_in_generate[0]], ["c_good"])
        self.assertFalse(final_state["abstained"])

    def test_graph_retries_up_to_two_rewrites_and_abstains(self) -> None:
        trace: list[str] = []
        generate_called = False

        def fake_retrieve(state: dict[str, Any]) -> dict[str, Any]:
            attempt = len(state["query_history"]) + 1
            trace.append(f"retrieve_{attempt}")
            p = _passage(f"c_{attempt}")
            pool = dict(state["retrieved_chunk_pool"])
            pool[p["chunk_id"]] = p
            return {
                "query_history": [*state["query_history"], state["current_query"]],
                "current_passages": [p],
                "retrieved_chunk_pool": pool,
            }

        def always_insufficient(_state: dict[str, Any]) -> dict[str, Any]:
            trace.append("grade_insufficient")
            return {
                "evidence_grade": "insufficient",
                "grade_reason": "Missing answerable facts",
                "accepted_passages": [],
            }

        def fake_rewrite(state: dict[str, Any]) -> dict[str, Any]:
            next_retry = state["retry_count"] + 1
            trace.append(f"rewrite_{next_retry}")
            return {
                "retry_count": next_retry,
                "current_query": f"{state['original_question']} (rewrite {next_retry})",
            }

        def unexpected_generate(_state: dict[str, Any]) -> dict[str, Any]:
            nonlocal generate_called
            generate_called = True
            return {"raw_answer": "Should not execute"}

        graph = build_agent_graph(
            retrieve_node=fake_retrieve,
            grade_node=always_insufficient,
            rewrite_node=fake_rewrite,
            generate_node=unexpected_generate,
            verify_node=lambda s: {"final_answer": s.get("raw_answer", "")},
        )

        final_state = graph.invoke(create_initial_state("What is GPT-4 parameter count?", user_id=self.user_id))
        self.assertFalse(generate_called)
        self.assertTrue(final_state["abstained"])
        self.assertEqual(final_state["final_answer"], DEFAULT_ABSTENTION_ANSWER)
        self.assertEqual(final_state["citations"], [])
        self.assertEqual(final_state["retry_count"], 2)
        self.assertEqual(len(final_state["query_history"]), 3)
        self.assertEqual(set(final_state["retrieved_chunk_pool"].keys()), {"c_1", "c_2", "c_3"})
        self.assertEqual([p["chunk_id"] for p in final_state["current_passages"]], ["c_3"])
        self.assertEqual(final_state["accepted_passages"], [])
        self.assertEqual(
            trace,
            [
                "retrieve_1",
                "grade_insufficient",
                "rewrite_1",
                "retrieve_2",
                "grade_insufficient",
                "rewrite_2",
                "retrieve_3",
                "grade_insufficient",
            ],
        )

    def test_graph_recovers_after_one_rewrite(self) -> None:
        def fake_retrieve(state: dict[str, Any]) -> dict[str, Any]:
            attempt = len(state["query_history"]) + 1
            p = _passage(f"c_{attempt}")
            pool = dict(state["retrieved_chunk_pool"])
            pool[p["chunk_id"]] = p
            return {
                "query_history": [*state["query_history"], state["current_query"]],
                "current_passages": [p],
                "retrieved_chunk_pool": pool,
            }

        def grade_second_pass_ok(state: dict[str, Any]) -> dict[str, Any]:
            if state["retry_count"] == 0:
                return {
                    "evidence_grade": "insufficient",
                    "grade_reason": "Need clearer terms",
                    "accepted_passages": [],
                }
            return {
                "evidence_grade": "sufficient",
                "grade_reason": "Found evidence on retry 1",
                "accepted_passages": list(state["current_passages"]),
            }

        graph = build_agent_graph(
            retrieve_node=fake_retrieve,
            grade_node=grade_second_pass_ok,
            rewrite_node=lambda s: {
                "retry_count": s["retry_count"] + 1,
                "current_query": "expanded query",
            },
            generate_node=lambda _s: {"raw_answer": "Recovered answer [1]."},
            verify_node=lambda s: {
                "final_answer": s["raw_answer"],
                "citations": [{"citation_number": 1, "chunk_id": "c_2"}],
            },
        )

        final_state = graph.invoke(create_initial_state("How does DPR work?", user_id=self.user_id))
        self.assertFalse(final_state["abstained"])
        self.assertEqual(final_state["retry_count"], 1)
        self.assertEqual(final_state["final_answer"], "Recovered answer [1].")
        self.assertEqual(set(final_state["retrieved_chunk_pool"].keys()), {"c_1", "c_2"})
        self.assertEqual([p["chunk_id"] for p in final_state["accepted_passages"]], ["c_2"])

    def test_route_guards_never_generate_without_accepted_passages(self) -> None:
        self.assertEqual(
            route_after_grading(
                {
                    "evidence_grade": "sufficient",
                    "accepted_passages": [],
                    "retry_count": 0,
                    "max_retries": 2,
                }
            ),
            "rewrite_query",
        )
        self.assertEqual(
            route_after_grading(
                {
                    "evidence_grade": "sufficient",
                    "accepted_passages": [],
                    "retry_count": 2,
                    "max_retries": 2,
                }
            ),
            "abstain",
        )
        self.assertEqual(route_after_rewrite({"abstained": True}), "__end__")
        self.assertEqual(route_after_rewrite({"abstained": False}), "retrieve")


if __name__ == "__main__":
    unittest.main()
