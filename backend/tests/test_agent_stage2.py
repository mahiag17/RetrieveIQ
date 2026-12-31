"""Offline Stage 2 tests for evidence grading, query rewriting, retries, and abstention."""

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
    BaseEvidenceGrader,
    BaseQueryRewriter,
    GeminiEvidenceGrader,
    GeminiQueryRewriter,
    GradingError,
    RewriterError,
    create_agent_workflow,
    create_initial_state,
    parse_grading_response,
    parse_rewritten_query,
)
from app.llm.base import BaseLLM, LLMError  # noqa: E402
from app.retrieval.dense import RetrievedPassage  # noqa: E402


def _passage(
    cid: str,
    *,
    doc_id: str = "dpr",
    page: int = 3,
    text: str | None = None,
    score: float = 1.0,
) -> RetrievedPassage:
    return {
        "chunk_id": cid,
        "doc_id": doc_id,
        "document_title": f"Paper {doc_id}",
        "page": page,
        "text": text or f"Passage text for {cid}.",
        "score": score,
    }


class _SequenceDispatcher:
    """Returns configured passage lists per retrieve call index."""

    def __init__(self, attempts: list[list[RetrievedPassage]]) -> None:
        self.attempts = attempts
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        method: str,
        question: str,
        db_session: Any,
        *,
        user_id: Any = None,
        top_k: int = 5,
        candidate_k: int = 20,
        doc_id: str | None = None,
    ) -> list[RetrievedPassage]:
        idx = len(self.calls)
        self.calls.append(
            {
                "method": method,
                "question": question,
                "db_session": db_session,
                "top_k": top_k,
                "candidate_k": candidate_k,
                "doc_id": doc_id,
            }
        )
        return list(self.attempts[idx]) if idx < len(self.attempts) else []


class _SequenceGrader(BaseEvidenceGrader):
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.calls: list[dict[str, Any]] = []

    def grade(self, question: str, passages: Any) -> Any:
        idx = len(self.calls)
        self.calls.append({"question": question, "passages": list(passages)})
        outcome = self.outcomes[idx] if idx < len(self.outcomes) else self.outcomes[-1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _SequenceRewriter(BaseQueryRewriter):
    def __init__(self, rewrites: list[Any]) -> None:
        self.rewrites = rewrites
        self.calls: list[dict[str, Any]] = []

    def rewrite(
        self,
        original_question: str,
        current_query: str,
        query_history: Any,
        grade_reason: str,
    ) -> str:
        idx = len(self.calls)
        self.calls.append(
            {
                "original_question": original_question,
                "current_query": current_query,
                "query_history": list(query_history),
                "grade_reason": grade_reason,
            }
        )
        item = self.rewrites[idx] if idx < len(self.rewrites) else self.rewrites[-1]
        if isinstance(item, Exception):
            raise item
        return item


class _SpyLLM(BaseLLM):
    def __init__(self, answer: str = "Grounded answer [1].") -> None:
        self.answer = answer
        self.calls: list[dict[str, Any]] = []

    def generate_answer(self, question: str, passages: Any) -> str:
        self.calls.append({"question": question, "passages": list(passages)})
        return self.answer


class TestGraderAndRewriterComponents(unittest.TestCase):
    def test_gemini_grader_has_no_default_score_threshold_and_parses_json(self) -> None:
        captured_prompts: list[dict[str, Any]] = []
        p_low = _passage("c1", score=-4.5, text="Actual relevant evidence despite negative score.")

        def fake_gen(**kwargs: Any) -> str:
            captured_prompts.append(kwargs)
            return '```json\n{"grade": "sufficient", "reason": "Direct match.", "relevant_chunk_ids": ["c1", "fabricated_id"]}\n```'

        grader = GeminiEvidenceGrader(text_generator=fake_gen)
        self.assertIsNone(grader.score_threshold)

        result = grader.grade("How does DPR work?", [p_low])
        self.assertEqual(len(captured_prompts), 1)
        self.assertEqual(result["grade"], "sufficient")
        self.assertEqual(result["relevant_chunk_ids"], ["c1"])

        # Empty retrieval returns insufficient without calling LLM.
        empty_res = grader.grade("How does DPR work?", [])
        self.assertEqual(empty_res["grade"], "insufficient")
        self.assertEqual(len(captured_prompts), 1)

    def test_gemini_grader_optional_threshold_and_malformed_or_error_handling(self) -> None:
        called = False

        def should_not_run(**_kw: Any) -> str:
            nonlocal called
            called = True
            return "{}"

        gated_grader = GeminiEvidenceGrader(
            text_generator=should_not_run, score_threshold=-1.0
        )
        res = gated_grader.grade("q", [_passage("c1", score=-2.0)])
        self.assertFalse(called)
        self.assertEqual(res["grade"], "insufficient")

        # Malformed responses must raise GradingError cleanly.
        for bad_raw in (
            "",
            "not json",
            '["list_root"]',
            '{"grade": "maybe", "reason": "x", "relevant_chunk_ids": []}',
            '{"grade": "sufficient", "reason": "", "relevant_chunk_ids": ["c1"]}',
            '{"grade": "sufficient", "reason": "ok", "relevant_chunk_ids": ["unknown_id"]}',
        ):
            with self.assertRaises(GradingError):
                parse_grading_response(bad_raw, [_passage("c1")])

        # API/timeout errors wrap into GradingError.
        def failing_gen(**_kw: Any) -> str:
            raise LLMError("Gemini API request timed out.")

        failing_grader = GeminiEvidenceGrader(text_generator=failing_gen)
        with self.assertRaises(GradingError):
            failing_grader.grade("q", [_passage("c1")])

    def test_gemini_rewriter_parsing_and_error_handling(self) -> None:
        self.assertEqual(
            parse_rewritten_query('{"rewritten_query": "DPR   bi-encoder  architecture"}'),
            "DPR bi-encoder architecture",
        )
        self.assertEqual(
            parse_rewritten_query('Suggested query: {"rewritten_query": "scaled dot-product attention"}'),
            "scaled dot-product attention",
        )
        self.assertEqual(parse_rewritten_query("LoRA low rank adaptation"), "LoRA low rank adaptation")

        for bad in ("", "   ", "{bad", '{"rewritten_query": ""}'):
            with self.assertRaises(RewriterError):
                parse_rewritten_query(bad)

        rewriter = GeminiQueryRewriter(
            text_generator=lambda **_kw: (_ for _ in ()).throw(TimeoutError("timed out"))
        )
        with self.assertRaises(RewriterError):
            rewriter.rewrite("original", "current", ["original"], "insufficient")


class TestAgentStage2Workflow(unittest.TestCase):
    def _run_workflow(
        self,
        question: str,
        dispatcher: _SequenceDispatcher,
        grader: BaseEvidenceGrader,
        rewriter: BaseQueryRewriter,
        llm: _SpyLLM,
    ) -> dict[str, Any]:
        graph = create_agent_workflow(
            dispatcher=dispatcher,
            grader=grader,
            rewriter=rewriter,
            llm=llm,
        )
        uid = uuid.uuid4()
        return graph.invoke(
            create_initial_state(question, user_id=uid, top_k=5, candidate_k=20, max_retries=2),
            config={"configurable": {"db_session": object(), "authenticated_user_id": str(uid)}},
        )

    def test_sufficient_first_attempt_zero_rewrites_and_filters_rejected_passages(self) -> None:
        p1 = _passage("c_rejected_1")
        p2 = _passage("c_accepted")
        p3 = _passage("c_rejected_2")
        dispatcher = _SequenceDispatcher([[p1, p2, p3]])
        grader = _SequenceGrader(
            [{"grade": "sufficient", "reason": "c_accepted answers it", "relevant_chunk_ids": ["c_accepted"]}]
        )
        rewriter = _SequenceRewriter(["unused rewrite"])
        llm = _SpyLLM("LoRA adapts attention weights [1].")

        out = self._run_workflow("What does LoRA adapt?", dispatcher, grader, rewriter, llm)

        self.assertFalse(out["abstained"])
        self.assertEqual(out["retry_count"], 0)
        self.assertEqual(len(dispatcher.calls), 1)
        self.assertEqual(len(rewriter.calls), 0)
        self.assertEqual(out["query_history"], ["What does LoRA adapt?"])

        # Check all 3 passage fields and verify rejected passages never reach generation.
        self.assertEqual([p["chunk_id"] for p in out["current_passages"]], ["c_rejected_1", "c_accepted", "c_rejected_2"])
        self.assertEqual(set(out["retrieved_chunk_pool"].keys()), {"c_rejected_1", "c_accepted", "c_rejected_2"})
        self.assertEqual([p["chunk_id"] for p in out["accepted_passages"]], ["c_accepted"])
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(llm.calls[0]["question"], "What does LoRA adapt?")
        self.assertEqual([p["chunk_id"] for p in llm.calls[0]["passages"]], ["c_accepted"])
        self.assertEqual(out["citations"][0]["chunk_id"], "c_accepted")

    def test_successful_first_rewrite_preserves_original_question_and_pool(self) -> None:
        p_attempt1 = _passage("c_miss_1")
        p_attempt2_bad = _passage("c_miss_2")
        p_attempt2_good = _passage("c_hit_2")
        dispatcher = _SequenceDispatcher([[p_attempt1], [p_attempt2_bad, p_attempt2_good]])
        grader = _SequenceGrader(
            [
                {"grade": "insufficient", "reason": "Need encoder specifics", "relevant_chunk_ids": []},
                {"grade": "sufficient", "reason": "c_hit_2 answers it", "relevant_chunk_ids": ["c_hit_2"]},
            ]
        )
        rewriter = _SequenceRewriter(["Dense Passage Retrieval BERT dual encoder"])
        llm = _SpyLLM("DPR uses dual BERT encoders [1].")

        out = self._run_workflow("How does DPR work?", dispatcher, grader, rewriter, llm)

        self.assertFalse(out["abstained"])
        self.assertEqual(out["retry_count"], 1)
        self.assertEqual(
            out["query_history"],
            ["How does DPR work?", "Dense Passage Retrieval BERT dual encoder"],
        )
        self.assertEqual(
            [p["chunk_id"] for p in out["current_passages"]],
            ["c_miss_2", "c_hit_2"],
        )
        self.assertEqual(
            set(out["retrieved_chunk_pool"].keys()),
            {"c_miss_1", "c_miss_2", "c_hit_2"},
        )
        self.assertEqual([p["chunk_id"] for p in out["accepted_passages"]], ["c_hit_2"])
        # Original question must remain unchanged for generation despite rewritten search query.
        self.assertEqual(llm.calls[0]["question"], "How does DPR work?")
        self.assertEqual([p["chunk_id"] for p in llm.calls[0]["passages"]], ["c_hit_2"])

    def test_successful_second_rewrite(self) -> None:
        dispatcher = _SequenceDispatcher(
            [[_passage("c1")], [_passage("c2")], [_passage("c3")]]
        )
        grader = _SequenceGrader(
            [
                {"grade": "insufficient", "reason": "miss 1", "relevant_chunk_ids": []},
                {"grade": "insufficient", "reason": "miss 2", "relevant_chunk_ids": []},
                {"grade": "sufficient", "reason": "hit on try 3", "relevant_chunk_ids": ["c3"]},
            ]
        )
        rewriter = _SequenceRewriter(["rewrite one", "rewrite two"])
        llm = _SpyLLM("Found on retry 2 [1].")

        out = self._run_workflow("Explain ColBERT MaxSim", dispatcher, grader, rewriter, llm)

        self.assertFalse(out["abstained"])
        self.assertEqual(out["retry_count"], 2)
        self.assertEqual(len(dispatcher.calls), 3)
        self.assertEqual(set(out["retrieved_chunk_pool"].keys()), {"c1", "c2", "c3"})
        self.assertEqual(llm.calls[0]["question"], "Explain ColBERT MaxSim")

    def test_insufficient_after_two_rewrites_abstains_without_llm_generation(self) -> None:
        dispatcher = _SequenceDispatcher(
            [[_passage("c1")], [_passage("c2")], [_passage("c3")]]
        )
        grader = _SequenceGrader(
            [
                {"grade": "insufficient", "reason": "missing 1", "relevant_chunk_ids": []},
                {"grade": "insufficient", "reason": "missing 2", "relevant_chunk_ids": []},
                {"grade": "insufficient", "reason": "missing 3", "relevant_chunk_ids": []},
            ]
        )
        rewriter = _SequenceRewriter(["q_r1", "q_r2", "q_r3_should_never_run"])
        llm = _SpyLLM()

        out = self._run_workflow("What is GPT-4 parameter count?", dispatcher, grader, rewriter, llm)

        self.assertTrue(out["abstained"])
        self.assertEqual(out["final_answer"], DEFAULT_ABSTENTION_ANSWER)
        self.assertEqual(out["citations"], [])
        self.assertEqual(out["retry_count"], 2)
        self.assertLessEqual(out["retry_count"], 2)
        self.assertEqual(len(dispatcher.calls), 3)
        self.assertEqual(len(rewriter.calls), 2)
        self.assertEqual(len(llm.calls), 0)
        self.assertEqual(out["accepted_passages"], [])
        self.assertEqual(set(out["retrieved_chunk_pool"].keys()), {"c1", "c2", "c3"})

    def test_duplicate_rewrite_causes_early_abstention_without_retry(self) -> None:
        dispatcher = _SequenceDispatcher([[_passage("c1")], [_passage("c2")]])
        grader = _SequenceGrader(
            [{"grade": "insufficient", "reason": "not relevant", "relevant_chunk_ids": []}]
        )
        # Normalizes to the exact original question -> must abstain immediately.
        rewriter = _SequenceRewriter(["  what  is  QLoRA? "])
        llm = _SpyLLM()

        out = self._run_workflow("What is QLoRA?", dispatcher, grader, rewriter, llm)

        self.assertTrue(out["abstained"])
        self.assertEqual(out["retry_count"], 0)
        self.assertEqual(len(dispatcher.calls), 1)
        self.assertEqual(len(llm.calls), 0)
        self.assertIn("duplicate", out["grade_reason"].lower())

    def test_malformed_grader_or_api_error_or_rewriter_failure_abstains_safely(self) -> None:
        # 1. Malformed grader dict returned directly to grade node
        llm_1 = _SpyLLM()
        out_malformed = self._run_workflow(
            "Question?",
            _SequenceDispatcher([[_passage("c1")]]),
            _SequenceGrader([{"grade": "broken", "reason": "oops", "relevant_chunk_ids": []}]),
            _SequenceRewriter(["r1"]),
            llm_1,
        )
        self.assertTrue(out_malformed["abstained"])
        self.assertEqual(len(llm_1.calls), 0)
        self.assertEqual(out_malformed["accepted_passages"], [])

        # 2. Grader raises timeout/API error -> abstain immediately without generation
        llm_2 = _SpyLLM()
        out_grader_err = self._run_workflow(
            "Question?",
            _SequenceDispatcher([[_passage("c1")]]),
            _SequenceGrader([GradingError("Gemini API request timed out.")]),
            _SequenceRewriter(["r1"]),
            llm_2,
        )
        self.assertTrue(out_grader_err["abstained"])
        self.assertEqual(len(llm_2.calls), 0)
        self.assertIn("failed", out_grader_err["grade_reason"].lower())

        # 3. Rewriter raises failure -> abstain without second retrieval or generation
        llm_3 = _SpyLLM()
        disp_3 = _SequenceDispatcher([[_passage("c1")], [_passage("c2")]])
        with self.assertLogs("app.agent.nodes", level="WARNING") as rewrite_logs:
            out_rewriter_err = self._run_workflow(
                "Question?",
                disp_3,
                _SequenceGrader(
                    [{"grade": "insufficient", "reason": "need more", "relevant_chunk_ids": []}]
                ),
                _SequenceRewriter([RewriterError("rewriter API down")]),
                llm_3,
            )
        self.assertTrue(out_rewriter_err["abstained"])
        self.assertEqual(out_rewriter_err["retry_count"], 0)
        self.assertEqual(len(disp_3.calls), 1)
        self.assertEqual(len(llm_3.calls), 0)
        self.assertIn("rewriting failed", out_rewriter_err["grade_reason"].lower())
        self.assertTrue(any("rewrite parsing/execution failed" in msg.lower() for msg in rewrite_logs.output))

    def test_evidence_accumulation_dedup_bounding_and_multipart_recovery(self) -> None:
        """Verify cross-attempt accumulation, deduplication, bounding, and multi-part recovery."""
        from app.agent import (
            AgentNodeError,
            accumulate_passages,
            build_agent_graph,
            make_generate_node,
            make_grade_node,
            make_retrieve_node,
            make_rewrite_node,
            make_verify_citations_node,
        )

        # 1. Deduplication keeps higher score without duplicating chunk_id, and bounds size.
        p_a1 = _passage("c_dup", page=2, score=1.5)
        p_a2 = _passage("c_dup", page=2, score=3.2)
        p_extra = [_passage(f"c_{i}", score=float(i) * 0.1) for i in range(1, 20)]
        merged = accumulate_passages([p_a1], [p_a2, *p_extra], max_passages=8)
        self.assertEqual(len(merged), 8)
        dup_entries = [p for p in merged if p["chunk_id"] == "c_dup"]
        self.assertEqual(len(dup_entries), 1)
        self.assertEqual(dup_entries[0]["score"], 3.2)

        # 2. Multi-part question regression:
        #    Attempt 1 finds Transformer architecture (p.3); Attempt 2 finds self-attention (p.4).
        p_arch = _passage(
            "attn_p0003_arch",
            doc_id="attention_is_all_you_need",
            page=3,
            text="The Transformer follows an encoder-decoder architecture with stacked layers.",
            score=2.8,
        )
        p_attn = _passage(
            "attn_p0004_self_attn",
            doc_id="attention_is_all_you_need",
            page=4,
            text="Scaled dot-product self-attention computes softmax(QK^T / sqrt(d_k))V.",
            score=3.1,
        )
        p_noise = _passage("noise_1", doc_id="other", page=1, score=0.4)

        dispatcher = _SequenceDispatcher(
            [
                [p_arch, p_noise],
                [p_attn, p_noise],
            ]
        )

        class _MultiPartGrader(BaseEvidenceGrader):
            def __init__(self) -> None:
                self.seen_candidate_ids: list[list[str]] = []

            def grade(self, question: str, passages: Any) -> Any:
                cids = [p["chunk_id"] for p in passages]
                self.seen_candidate_ids.append(cids)
                has_arch = "attn_p0003_arch" in cids
                has_attn = "attn_p0004_self_attn" in cids
                if has_arch and has_attn:
                    return {
                        "grade": "sufficient",
                        "reason": "Combined architecture and self-attention passages cover both parts.",
                        "relevant_chunk_ids": ["attn_p0003_arch", "attn_p0004_self_attn"],
                    }
                return {
                    "grade": "insufficient",
                    "reason": "Has architecture overview, missing self-attention mechanism.",
                    "relevant_chunk_ids": [],
                }

        grader = _MultiPartGrader()
        rewriter = _SequenceRewriter(["Attention Is All You Need scaled dot-product self-attention"])
        llm = _SpyLLM("The Transformer uses stacked encoder-decoder layers [2] with scaled dot-product self-attention [1].")

        with self.assertLogs("app.agent.nodes", level="INFO") as info_logs:
            out = self._run_workflow(
                "What is the Transformer architecture and how does self-attention work?",
                dispatcher,
                grader,
                rewriter,
                llm,
            )

        self.assertFalse(out["abstained"])
        self.assertEqual(out["retry_count"], 1)
        # Attempt 2 grader received BOTH accumulated passages (arch + attn), deduplicated noise_1 once.
        self.assertEqual(
            set(grader.seen_candidate_ids[1]),
            {"attn_p0003_arch", "attn_p0004_self_attn", "noise_1"},
        )
        # Current-attempt passages preserve attempt 2's exact list.
        self.assertEqual(
            [p["chunk_id"] for p in out["current_passages"]],
            ["attn_p0004_self_attn", "noise_1"],
        )
        # Accepted passages include evidence from BOTH attempts cleanly with verified citations.
        self.assertEqual(
            {p["chunk_id"] for p in out["accepted_passages"]},
            {"attn_p0003_arch", "attn_p0004_self_attn"},
        )
        self.assertEqual(len(out["citations"]), 2)
        self.assertTrue(any("attempt=2" in log and "accumulated=3" in log for log in info_logs.output))

        # 3. Unexpected internal exception in grader or rewriter raises AgentNodeError (not masked as abstention).
        class _BuggyGrader(BaseEvidenceGrader):
            def grade(self, question: str, passages: Any) -> Any:
                raise RuntimeError("unexpected bug in grader")

        buggy_graph = build_agent_graph(
            retrieve_node=make_retrieve_node(
                _SequenceDispatcher([[_passage("c1")]]),
                max_accumulated_passages=4,
            ),
            grade_node=make_grade_node(_BuggyGrader()),
            rewrite_node=make_rewrite_node(_SequenceRewriter(["r1"])),
            generate_node=make_generate_node(_SpyLLM()),
            verify_node=make_verify_citations_node(),
        )
        uid = uuid.uuid4()
        with self.assertRaises(AgentNodeError):
            buggy_graph.invoke(
                create_initial_state("Question?", user_id=uid),
                config={
                    "configurable": {
                        "db_session": object(),
                        "conversation_id": "conv-bug",
                        "authenticated_user_id": str(uid),
                    }
                },
            )


if __name__ == "__main__":
    unittest.main()
