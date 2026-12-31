"""Offline unit and integration tests for Phase 7 Agent vs. No-Agent evaluation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping, Sequence

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agent.grader import BaseEvidenceGrader, EvidenceGradingResult, GradingError  # noqa: E402
from app.agent.rewriter import BaseQueryRewriter, RewriterError  # noqa: E402
from app.citations.verifier import CitationVerifier  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import Document, DocumentChunk, EvaluationRun  # noqa: E402
from app.evaluation.agent_eval import (  # noqa: E402
    DEFAULT_BACKOFF_BASE_SECONDS,
    DEFAULT_TRANSIENT_RETRIES,
    AgentComparisonEvaluator,
    AgentEvaluationError,
    _GeminiCallManager,
    _compute_abstention_metrics,
    _compute_paired_comparison,
    compute_bigram_f1,
    compute_numeric_and_fact_overlap,
    compute_token_f1,
    render_agent_eval_markdown_report,
    save_agent_eval_markdown_report,
)
from app.llm.base import BaseLLM, LLMConfigurationError, LLMError  # noqa: E402
from app.retrieval.dense import RetrievedPassage  # noqa: E402
from scripts import run_agent_eval  # noqa: E402


def _make_passage(
    chunk_id: str,
    *,
    doc_id: str = "doc_a",
    title: str = "Paper A",
    page: int = 1,
    text: str = "Transformers use self-attention with 8 heads.",
    score: float = 0.85,
) -> RetrievedPassage:
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "document_title": title,
        "page": page,
        "text": text,
        "score": score,
    }


def _seed_sqlite_corpus(session: Any, extra_docs: int = 2) -> None:
    docs_by_id: dict[str, Document] = {}
    for idx in range(extra_docs):
        doc_id = f"doc_{idx}"
        doc = Document(
            doc_id=doc_id,
            title=f"Paper {idx}",
            filename=f"{doc_id}.pdf",
            file_path=f"backend/data/papers/{doc_id}.pdf",
            page_count=5,
            status="completed",
        )
        session.add(doc)
        session.flush()
        docs_by_id[doc_id] = doc

    seeded_chunks = [
        ("c_first_rel", "doc_0", 2),
        ("c_retry_rel", "doc_1", 4),
        ("c_never_found", "doc_0", 5),
        ("c_rel_1", "doc_0", 1),
    ]
    for cid, doc_id, page in seeded_chunks:
        session.add(
            DocumentChunk(
                chunk_id=cid,
                document_id=docs_by_id[doc_id].id,
                doc_id=doc_id,
                page=page,
                text="Sample chunk text.",
            )
        )
    session.commit()


class FakeDispatcher:
    def __init__(self, routes: Mapping[str, list[RetrievedPassage]]) -> None:
        self.routes = dict(routes)
        self.calls: list[dict[str, Any]] = []

    def retrieve_unrestricted_for_benchmark(
        self,
        *,
        method: str,
        question: str,
        db_session: Any,
        top_k: int = 5,
        candidate_k: int = 20,
        doc_id: str | None = None,
        trusted_benchmark: bool = True,
    ) -> list[RetrievedPassage]:
        return self.retrieve(
            method=method,
            question=question,
            db_session=db_session,
            top_k=top_k,
            candidate_k=candidate_k,
            doc_id=doc_id,
        )

    def retrieve(
        self,
        *,
        method: str,
        question: str,
        db_session: Any,
        user_id: Any = None,
        top_k: int = 5,
        candidate_k: int = 20,
        doc_id: str | None = None,
    ) -> list[RetrievedPassage]:
        self.calls.append(
            {
                "method": method,
                "question": question,
                "top_k": top_k,
                "candidate_k": candidate_k,
                "doc_id": doc_id,
            }
        )
        passages = self.routes.get(question, [])
        return [dict(p) for p in passages[:top_k]]  # type: ignore[misc]


class ScriptedLLM(BaseLLM):
    model_name = "fake-gemini-2.5-flash"

    def __init__(
        self,
        answers_by_question: Mapping[str, str],
        *,
        fail_first_n_rate_limit: int = 0,
        permanent_fail_question: str | None = None,
        judge_payloads: Mapping[str, str] | None = None,
    ) -> None:
        self.answers = dict(answers_by_question)
        self.fail_first_n_rate_limit = fail_first_n_rate_limit
        self.permanent_fail_question = permanent_fail_question
        self.judge_payloads = dict(judge_payloads or {})
        self.calls: list[tuple[str, int]] = []
        self.judge_calls: int = 0
        self._rate_limit_attempts = 0

    def generate_answer(
        self,
        question: str,
        passages: Sequence[RetrievedPassage],
    ) -> str:
        self.calls.append((question, len(passages)))
        if self._rate_limit_attempts < self.fail_first_n_rate_limit:
            self._rate_limit_attempts += 1
            raise LLMError("429 RESOURCE_EXHAUSTED: rate limit exceeded")
        if self.permanent_fail_question and question == self.permanent_fail_question:
            raise LLMError("500 internal error")
        return self.answers[question]

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        response_mime_type: str | None = None,
    ) -> str:
        self.judge_calls += 1
        for q, raw in self.judge_payloads.items():
            if q in user_prompt:
                return raw
        return '{"score": 2, "faithfulness_supported": true, "reason": "Supported"}'


class ScriptedGrader(BaseEvidenceGrader):
    def __init__(
        self,
        decisions_by_query_chunk: Mapping[str, tuple[str, str]] | None = None,
        *,
        raise_on_first_chunk: str | None = None,
    ) -> None:
        self.decisions = dict(decisions_by_query_chunk or {})
        self.raise_on_first_chunk = raise_on_first_chunk
        self.calls: list[tuple[str, list[str]]] = []

    def grade(
        self, question: str, passages: Sequence[RetrievedPassage]
    ) -> EvidenceGradingResult:
        chunk_ids = [p["chunk_id"] for p in passages]
        self.calls.append((question, chunk_ids))
        if not passages:
            return EvidenceGradingResult(
                grade="insufficient",
                reason="No passages",
                relevant_chunk_ids=[],
            )
        first_cid = passages[0]["chunk_id"]
        if self.raise_on_first_chunk and first_cid == self.raise_on_first_chunk:
            raise RuntimeError("Simulated grader timeout error")
        decision = self.decisions.get(first_cid, ("sufficient", "Direct answer present"))
        grade, reason = decision
        return EvidenceGradingResult(
            grade=grade,  # type: ignore[typeddict-item]
            reason=reason,
            relevant_chunk_ids=[first_cid] if grade == "sufficient" else [],
        )


class ScriptedRewriter(BaseQueryRewriter):
    def __init__(self, rewrites_by_query: Mapping[str, str]) -> None:
        self.rewrites = dict(rewrites_by_query)
        self.calls: list[tuple[str, str, list[str]]] = []

    def rewrite(
        self,
        original_question: str,
        current_query: str,
        query_history: Sequence[str],
        grade_reason: str,
    ) -> str:
        self.calls.append((original_question, current_query, list(query_history)))
        return self.rewrites[current_query]


class FakeClock:
    def __init__(self, step_seconds: float = 0.01) -> None:
        self.now = 100.0
        self.step = step_seconds

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class TestDeterministicAnswerMetrics(unittest.TestCase):
    def test_token_and_bigram_f1_exact_and_partial(self) -> None:
        self.assertAlmostEqual(
            compute_token_f1("Transformers use 8 attention heads [1].", "Transformers use 8 attention heads."),
            1.0,
        )
        self.assertAlmostEqual(
            compute_bigram_f1("Transformers use 8 attention heads [1].", "Transformers use 8 attention heads."),
            1.0,
        )
        self.assertEqual(compute_token_f1("", "Transformers use 8 attention heads."), 0.0)
        partial = compute_token_f1("Transformers use attention.", "Transformers use 8 attention heads.")
        self.assertGreater(partial, 0.0)
        self.assertLess(partial, 1.0)

    def test_numeric_and_key_fact_overlap(self) -> None:
        res = compute_numeric_and_fact_overlap(
            "BLEU score reached 28.4 with d_model=512.",
            "The model achieved 28.4 BLEU using 8 layers and d_model=512.",
        )
        self.assertEqual(res["numeric_count"], 3)
        self.assertAlmostEqual(res["numeric_recall"], 2 / 3)
        self.assertGreater(res["key_fact_count"], 0)
        self.assertGreater(res["key_fact_recall"], 0.0)


class TestAgentComparisonEvaluator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.engine = create_engine("sqlite:///:memory:", future=True)
        Base.metadata.create_all(self.engine)
        SessionLocal = sessionmaker(bind=self.engine, future=True)
        self.session = SessionLocal()
        _seed_sqlite_corpus(self.session)

        self.benchmark_path = self.tmp_path / "benchmark.json"
        self.qrels_path = self.tmp_path / "qrels.json"
        self._write_synthetic_benchmark_and_qrels()

    def tearDown(self) -> None:
        self.session.close()
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _write_synthetic_benchmark_and_qrels(self) -> None:
        benchmark = {
            "benchmark_name": "synthetic_eval",
            "questions": [
                {
                    "question_id": "q_ans_first",
                    "question": "What dimension does model A use?",
                    "question_type": "factual",
                    "is_answerable": True,
                    "doc_id": "doc_0",
                    "page_number": 2,
                    "expected_answer": "Model A uses dimension 512.",
                },
                {
                    "question_id": "q_ans_retry",
                    "question": "How does method B optimize training?",
                    "question_type": "technical",
                    "is_answerable": True,
                    "doc_id": "doc_1",
                    "page_number": 4,
                    "expected_answer": "Method B uses AdamW with learning rate 0.001.",
                },
                {
                    "question_id": "q_ans_exhausted",
                    "question": "What batch size does method C use?",
                    "question_type": "factual",
                    "is_answerable": True,
                    "doc_id": "doc_0",
                    "page_number": 5,
                    "expected_answer": "Method C uses batch size 64.",
                },
                {
                    "question_id": "q_unans_abstain",
                    "question": "What is the author favorite color?",
                    "question_type": "unanswerable",
                    "is_answerable": False,
                },
            ],
        }
        qrels = {
            "reviewed": True,
            "qrels": [
                {"question_id": "q_ans_first", "relevant_chunk_ids": ["c_first_rel"]},
                {"question_id": "q_ans_retry", "relevant_chunk_ids": ["c_retry_rel"]},
                {"question_id": "q_ans_exhausted", "relevant_chunk_ids": ["c_never_found"]},
            ],
        }
        self.benchmark_path.write_text(json.dumps(benchmark), encoding="utf-8")
        self.qrels_path.write_text(json.dumps(qrels), encoding="utf-8")

    def test_end_to_end_agent_vs_no_agent_metrics_provenance_and_db_persistence(self) -> None:
        p_first = _make_passage("c_first_rel", doc_id="doc_0", title="Paper 0", page=2, score=0.9)
        p_retry_bad = _make_passage("c_retry_noise", doc_id="doc_1", title="Paper 1", page=1, score=0.4)
        p_retry_good = _make_passage("c_retry_rel", doc_id="doc_1", title="Paper 1", page=4, score=0.92)
        p_exh_1 = _make_passage("c_exh_1", doc_id="doc_0", title="Paper 0", page=1, score=0.2)
        p_exh_2 = _make_passage("c_exh_2", doc_id="doc_0", title="Paper 0", page=2, score=0.21)
        p_exh_3 = _make_passage("c_exh_3", doc_id="doc_0", title="Paper 0", page=3, score=0.22)
        p_unans = _make_passage("c_unans_noise", doc_id="doc_0", title="Paper 0", page=3, score=0.1)

        dispatcher = FakeDispatcher(
            {
                "warmup query": [p_first],
                "What dimension does model A use?": [p_first],
                "How does method B optimize training?": [p_retry_bad],
                "method B AdamW optimization": [p_retry_good],
                "What batch size does method C use?": [p_exh_1],
                "method C batch size alt 1": [p_exh_2],
                "method C batch size alt 2": [p_exh_3],
                "What is the author favorite color?": [p_unans],
            }
        )

        # In no_agent, q_unans_abstain hallucinates an out-of-range citation [9] -> caught by verifier!
        llm = ScriptedLLM(
            {
                "What dimension does model A use?": "Model A uses dimension 512 [1].",
                "How does method B optimize training?": "Method B uses AdamW with learning rate 0.001 [1].",
                "What batch size does method C use?": "Cannot tell from context [1].",
                "What is the author favorite color?": "Blue is the favorite color [9].",
            },
            judge_payloads={
                "What dimension does model A use?": '{"score": 2, "faithfulness_supported": true, "reason": "Exact"}'
            },
        )
        grader = ScriptedGrader(
            {
                "c_first_rel": ("sufficient", "Has dimension 512"),
                "c_retry_noise": ("insufficient", "Missing AdamW details"),
                "c_retry_rel": ("sufficient", "Contains AdamW and lr"),
                "c_exh_1": ("insufficient", "No batch size"),
                "c_exh_2": ("insufficient", "Still no batch size"),
                "c_exh_3": ("insufficient", "Exhausted"),
                "c_unans_noise": ("insufficient", "Unrelated text"),
            }
        )
        rewriter = ScriptedRewriter(
            {
                "How does method B optimize training?": "method B AdamW optimization",
                "What batch size does method C use?": "method C batch size alt 1",
                "method C batch size alt 1": "method C batch size alt 2",
                "What is the author favorite color?": "author favorite color bio",
                "author favorite color bio": "author favorite color interview",
            }
        )
        # Missing routes for unanswerable rewrites yield empty passages -> agent abstains after max retries.

        evaluator = AgentComparisonEvaluator(
            dispatcher=dispatcher,
            llm=llm,
            grader=grader,
            rewriter=rewriter,
            verifier=CitationVerifier(),
            benchmark_path=self.benchmark_path,
            qrels_path=self.qrels_path,
            timer=FakeClock(),
            sleep_fn=lambda _: None,
        )

        result = evaluator.run(
            self.session,
            run_name="unit_phase7_run",
            top_k=5,
            candidate_k=15,
            max_retries=2,
            skip_judge=True,
            warmup_query="warmup query",
            persist_to_db=True,
        )

        # Warmup isolated + every dispatcher call had doc_id=None and identical config
        self.assertEqual(dispatcher.calls[0]["question"], "warmup query")
        self.assertTrue(all(c["doc_id"] is None for c in dispatcher.calls))
        self.assertTrue(all(c["method"] == "hybrid_rerank" for c in dispatcher.calls))
        self.assertTrue(all(c["top_k"] == 5 and c["candidate_k"] == 15 for c in dispatcher.calls))

        na = result["pipelines"]["no_agent"]
        ag = result["pipelines"]["agent"]

        # No-agent made 1 retrieval per question (plus 1 warmup)
        # Agent: q_ans_first (1) + q_ans_retry (2) + q_ans_exhausted (3) + q_unans (3) = 9 calls
        # Plus no_agent: 4 calls + warmup: 1 call = 14 total dispatcher calls
        self.assertEqual(len(dispatcher.calls), 14)

        # Retrieval quality: no_agent found 1/3 (q_ans_first only); agent recovered q_ans_retry -> 2/3!
        self.assertAlmostEqual(na["retrieval_final_attempt"]["recall_at_5"], 1 / 3)
        self.assertAlmostEqual(ag["retrieval_final_attempt"]["recall_at_5"], 2 / 3)
        self.assertAlmostEqual(ag["retrieval_cumulative_pool"]["recall_at_5"], 2 / 3)

        # Agent retry diagnostics: 1/3 first-pass, 2/3 triggered, 1/2 recovered
        diag = ag["agent_retry_diagnostics"]
        self.assertAlmostEqual(diag["answerable_first_pass_sufficiency_rate"], 1 / 3)
        self.assertAlmostEqual(diag["answerable_retry_triggered_rate"], 2 / 3)
        self.assertAlmostEqual(diag["answerable_retry_recovery_rate"], 1 / 2)

        # Agent had 1 false abstention (q_ans_exhausted abstained cleanly because retries exhausted)
        # and 1 correct unanswerable abstention (q_unans_abstain)
        ag_abs = ag["abstention_quality"]
        self.assertEqual(ag_abs["correct_unanswerable_abstentions"], 1)
        self.assertEqual(ag_abs["false_abstentions"], 1)
        self.assertAlmostEqual(ag_abs["unanswerable_abstention_rate"], 1.0)
        self.assertAlmostEqual(ag_abs["false_abstention_rate"], 1 / 3)

        # No-agent q_unans_abstain produced [9] which failed citation verification and became safe abstention
        na_cit = na["citation_quality"]
        self.assertEqual(na_cit["invalid_or_out_of_range_citation_rate"], 0.25)
        self.assertIn("does not verify semantic claim faithfulness", na_cit["note"])

        # Agent citations matched expected doc/page on both answered answerable questions -> 1.0 page precision
        self.assertAlmostEqual(ag["citation_quality"]["citation_page_precision"], 1.0)

        # Gemini calls recorded accurately
        self.assertEqual(na["gemini_cost"]["total_calls"], 4)
        self.assertEqual(na["gemini_cost"]["calls_by_stage"]["judge"], 0)
        self.assertGreater(ag["gemini_cost"]["calls_by_stage"]["grade"], 0)
        self.assertGreater(ag["gemini_cost"]["calls_by_stage"]["rewrite"], 0)

        # Verify persisted DB row exists with status="completed" and paired comparison present
        db_row = self.session.execute(
            select(EvaluationRun).where(EvaluationRun.run_name == "unit_phase7_run")
        ).scalar_one()
        self.assertEqual(db_row.status, "completed")
        self.assertEqual(result["run_status"], "completed")
        self.assertFalse(result["paired_comparison"]["has_pipeline_errors"])
        self.assertEqual(result["paired_comparison"]["common_ok_question_count"], 4)
        self.assertEqual(db_row.metrics["pipelines"]["agent"]["retrieval_final_attempt"]["recall_at_5"], ag["retrieval_final_attempt"]["recall_at_5"])

        # Markdown report generation works and avoids passage text leakage
        md_path = self.tmp_path / "report.md"
        save_agent_eval_markdown_report(result, md_path)
        md_text = render_agent_eval_markdown_report(result)
        self.assertEqual(md_path.read_text(encoding="utf-8"), md_text)
        self.assertIn("Agent vs. No-Agent Evaluation Report", md_text)
        self.assertIn("Provenance vs. faithfulness", md_text)

    def test_cumulative_pool_differs_from_final_attempt_when_early_chunk_dropped(self) -> None:
        # Attempt 1 finds c_first_rel (grade insufficient here to force rewrite),
        # Attempt 2 returns c_other (not in qrels, grade sufficient).
        # Final attempt only sees c_other (Recall=0), cumulative pool contains c_first_rel (Recall=1).
        benchmark = {
            "benchmark_name": "pool_vs_final",
            "questions": [
                {
                    "question_id": "q_split",
                    "question": "Original question",
                    "question_type": "conceptual",
                    "is_answerable": True,
                    "doc_id": "doc_0",
                    "page_number": 1,
                    "expected_answer": "Alpha beta.",
                }
            ],
        }
        qrels = {"reviewed": True, "qrels": [{"question_id": "q_split", "relevant_chunk_ids": ["c_rel_1"]}]}
        self.benchmark_path.write_text(json.dumps(benchmark), encoding="utf-8")
        self.qrels_path.write_text(json.dumps(qrels), encoding="utf-8")

        p1 = _make_passage("c_rel_1", doc_id="doc_0", title="Paper 0", page=1)
        p2 = _make_passage("c_nonrel_2", doc_id="doc_0", title="Paper 0", page=2)
        dispatcher = FakeDispatcher({"Original question": [p1], "Rewritten question": [p2]})
        grader = ScriptedGrader(
            {"c_rel_1": ("insufficient", "Need more"), "c_nonrel_2": ("sufficient", "OK")}
        )
        rewriter = ScriptedRewriter({"Original question": "Rewritten question"})
        llm = ScriptedLLM({"Original question": "Alpha beta [1]."})

        evaluator = AgentComparisonEvaluator(
            dispatcher=dispatcher,
            llm=llm,
            grader=grader,
            rewriter=rewriter,
            verifier=CitationVerifier(),
            benchmark_path=self.benchmark_path,
            qrels_path=self.qrels_path,
            timer=FakeClock(),
            sleep_fn=lambda _: None,
        )
        res = evaluator.run(self.session, persist_to_db=False, skip_judge=True)
        ag = res["pipelines"]["agent"]
        self.assertEqual(ag["retrieval_final_attempt"]["recall_at_10"], 0.0)
        self.assertEqual(ag["retrieval_cumulative_pool"]["recall_at_10"], 1.0)
        self.assertEqual(ag["retrieval_cumulative_pool"]["full_pool_recall"], 1.0)

    def test_rate_limit_backoff_and_api_errors_not_counted_as_abstention(self) -> None:
        p1 = _make_passage("c_first_rel", doc_id="doc_0", title="Paper 0", page=2)
        p2 = _make_passage("c_retry_rel", doc_id="doc_1", title="Paper 1", page=4)
        p_err = _make_passage("c_err", doc_id="doc_0", title="Paper 0", page=5)
        p_unans = _make_passage("c_u", doc_id="doc_0", title="Paper 0", page=3)

        dispatcher = FakeDispatcher(
            {
                "warmup": [p1],
                "What dimension does model A use?": [p1],
                "How does method B optimize training?": [p2],
                "What batch size does method C use?": [p_err],
                "What is the author favorite color?": [p_unans],
            }
        )
        sleeps: list[float] = []
        # First call gets 429 then succeeds; q_ans_exhausted fails permanently; grader fails on c_err!
        llm = ScriptedLLM(
            {
                "What dimension does model A use?": "Model A uses dimension 512 [1].",
                "How does method B optimize training?": "Method B uses AdamW with learning rate 0.001 [1].",
                "What batch size does method C use?": "64 [1].",
                "What is the author favorite color?": "Insufficient context.",
            },
            fail_first_n_rate_limit=1,
        )
        # Fail grader on c_err so agent must record an API error instead of silent abstention
        grader = ScriptedGrader(
            {"c_first_rel": ("sufficient", "OK"), "c_retry_rel": ("sufficient", "OK")},
            raise_on_first_chunk="c_err",
        )
        rewriter = ScriptedRewriter({"What is the author favorite color?": "missing_rewrite"})

        evaluator = AgentComparisonEvaluator(
            dispatcher=dispatcher,
            llm=llm,
            grader=grader,
            rewriter=rewriter,
            verifier=CitationVerifier(),
            benchmark_path=self.benchmark_path,
            qrels_path=self.qrels_path,
            delay_seconds=0.1,
            max_rate_limit_retries=2,
            backoff_base_seconds=0.5,
            timer=FakeClock(),
            sleep_fn=sleeps.append,
            jitter_fn=lambda: 0.0,
        )
        cache_file = self.tmp_path / "cache.json"
        res = evaluator.run(
            self.session,
            persist_to_db=False,
            skip_judge=True,
            warmup_query="warmup",
            cache_path=cache_file,
        )

        # Backoff + delay sleeps occurred
        self.assertIn(0.5, sleeps)
        self.assertIn(0.1, sleeps)

        # Agent errored on q_ans_exhausted due to grader error -> NOT counted as abstention
        # and DB run persisted with completed_with_errors if persisted.
        ag = res["pipelines"]["agent"]
        self.assertEqual(res["run_status"], "completed_with_errors")
        self.assertEqual(ag["error_count"], 1)
        self.assertEqual(ag["errors"][0]["question_id"], "q_ans_exhausted")
        self.assertEqual(ag["abstention_quality"]["error_excluded_count"], 1)
        self.assertEqual(ag["abstention_quality"]["answerable_errors"], 1)
        self.assertEqual(ag["abstention_quality"]["false_abstentions"], 0)
        self.assertTrue(cache_file.exists())

        # Optional judge runs when skip_judge=False
        res_judge = evaluator.run(
            self.session,
            question_ids=["q_ans_first"],
            persist_to_db=False,
            skip_judge=False,
            warmup_query="warmup",
        )
        self.assertEqual(
            res_judge["pipelines"]["no_agent"]["answer_quality"]["llm_judge"]["mean_score_0_to_2"],
            2.0,
        )

    def test_real_benchmark_and_reviewed_qrels_load_52_questions(self) -> None:
        real_benchmark = BACKEND_ROOT / "data" / "benchmark.json"
        real_qrels = BACKEND_ROOT / "data" / "benchmark_qrels.json"
        data = json.loads(real_benchmark.read_text(encoding="utf-8"))
        qrels = json.loads(real_qrels.read_text(encoding="utf-8"))
        self.assertEqual(len(data["questions"]), 52)
        self.assertEqual(sum(1 for q in data["questions"] if q["is_answerable"]), 45)
        self.assertEqual(sum(1 for q in data["questions"] if not q["is_answerable"]), 7)
        self.assertTrue(qrels["reviewed"])
        self.assertEqual(len(qrels["qrels"]), 45)

    def test_cli_flags_dry_run_and_error_handling(self) -> None:
        calls: list[dict[str, Any]] = []

        class StubEvaluator:
            def run(self, db_session: Any, **kwargs: Any) -> dict[str, Any]:
                calls.append(kwargs)
                return {
                    "run_name": kwargs["run_name"],
                    "evaluation_run_id": None,
                    "evaluated_at": "2026-01-01T00:00:00Z",
                    "benchmark_sha256": "a" * 64,
                    "qrels_sha256": "b" * 64,
                    "qrels_reviewed": True,
                    "corpus": {"documents": 9, "chunks": 2008},
                    "counts": {"total_questions": 2, "answerable": 1, "unanswerable": 1, "relevant_chunk_ids": 1},
                    "warmup": {"warmup_query": "w", "first_warmup_ms": 1.0},
                    "config": {
                        "retrieval_method": "hybrid_rerank",
                        "top_k": kwargs["top_k"],
                        "candidate_k": kwargs["candidate_k"],
                        "max_retries": kwargs["max_retries"],
                        "gemini_model": "gemini-2.5-flash",
                        "score_threshold": None,
                        "skip_judge": kwargs["skip_judge"],
                    },
                    "pipelines": {
                        "no_agent": {
                            "total_questions": 2,
                            "completed_questions": 2,
                            "error_count": 0,
                            "errors": [],
                            "retrieval_final_attempt": {"recall_at_5": 1.0, "recall_at_10": 1.0, "hit_at_5": 1.0, "hit_at_10": 1.0, "mrr": 1.0},
                            "answer_quality": {"mean_token_f1_all": 1.0, "mean_bigram_f1_all": 1.0, "mean_key_fact_recall_all": 1.0, "mean_numeric_recall": None},
                            "citation_quality": {"valid_citation_rate": 1.0, "invalid_or_out_of_range_citation_rate": 0.0, "citation_provenance_failure_rate": 0.0, "uncited_answer_rate": 0.0, "citation_page_precision": 1.0, "note": ""},
                            "abstention_quality": {"correct_unanswerable_abstentions": 1, "unanswerable_total": 1, "unanswerable_abstention_rate": 1.0, "false_abstentions": 0, "answerable_total": 1, "false_abstention_rate": 0.0, "abstention_precision": 1.0, "abstention_recall": 1.0, "abstention_f1": 1.0, "abstention_accuracy": 1.0},
                            "latency": {"total_ms": {"mean_ms": 10.0, "p50_ms": 10.0, "p95_ms": 10.0}, "per_stage_ms": {}},
                            "gemini_cost": {"total_calls": 2, "avg_calls_per_query": 1.0, "calls_by_stage": {"generate": 2, "grade": 0, "rewrite": 0, "judge": 0}},
                        },
                        "agent": {
                            "total_questions": 2,
                            "completed_questions": 2,
                            "error_count": 0,
                            "errors": [],
                            "retrieval_final_attempt": {"recall_at_5": 1.0, "recall_at_10": 1.0, "hit_at_5": 1.0, "hit_at_10": 1.0, "mrr": 1.0},
                            "retrieval_cumulative_pool": {"recall_at_5": 1.0, "recall_at_10": 1.0, "hit_at_5": 1.0, "hit_at_10": 1.0, "mrr": 1.0, "full_pool_recall": 1.0},
                            "agent_retry_diagnostics": {
                                "answerable_first_pass_sufficiency_rate": 1.0,
                                "answerable_retry_triggered_rate": 0.0,
                                "answerable_retry_recovery_rate": 0.0,
                                "avg_retrieval_attempts_all": 1.0,
                                "avg_retrieval_attempts_answerable": 1.0,
                            },
                            "answer_quality": {"mean_token_f1_all": 1.0, "mean_bigram_f1_all": 1.0, "mean_key_fact_recall_all": 1.0, "mean_numeric_recall": None},
                            "citation_quality": {"valid_citation_rate": 1.0, "invalid_or_out_of_range_citation_rate": 0.0, "citation_provenance_failure_rate": 0.0, "uncited_answer_rate": 0.0, "citation_page_precision": 1.0, "note": ""},
                            "abstention_quality": {"correct_unanswerable_abstentions": 1, "unanswerable_total": 1, "unanswerable_abstention_rate": 1.0, "false_abstentions": 0, "answerable_total": 1, "false_abstention_rate": 0.0, "abstention_precision": 1.0, "abstention_recall": 1.0, "abstention_f1": 1.0, "abstention_accuracy": 1.0},
                            "latency": {"total_ms": {"mean_ms": 20.0, "p50_ms": 20.0, "p95_ms": 20.0}, "per_stage_ms": {}},
                            "gemini_cost": {"total_calls": 4, "avg_calls_per_query": 2.0, "calls_by_stage": {"generate": 1, "grade": 2, "rewrite": 1, "judge": 0}},
                        },
                    },
                }

        SessionLocal = sessionmaker(bind=self.engine, future=True)
        out_md = self.tmp_path / "cli_report.md"
        exit_dry = run_agent_eval.main(
            [
                "--run-name",
                "cli_smoke",
                "--limit",
                "2",
                "--skip-judge",
                "--dry-run",
                "--output",
                str(out_md),
            ],
            session_factory=SessionLocal,
            evaluator_factory=lambda **_: StubEvaluator(),
        )
        self.assertEqual(exit_dry, 0)
        self.assertEqual(calls[0]["persist_to_db"], False)
        self.assertEqual(calls[0]["skip_judge"], True)
        self.assertEqual(calls[0]["limit"], 2)
        self.assertFalse(out_md.exists())

        exit_nodb = run_agent_eval.main(
            [
                "--run-name",
                "cli_smoke",
                "--no-db",
                "--output",
                str(out_md),
            ],
            session_factory=SessionLocal,
            evaluator_factory=lambda **_: StubEvaluator(),
        )
        self.assertEqual(exit_nodb, 0)
        self.assertEqual(calls[1]["persist_to_db"], False)
        self.assertTrue(out_md.exists())

    def test_unreviewed_qrels_raises_error(self) -> None:
        self.qrels_path.write_text(json.dumps({"reviewed": False, "qrels": []}), encoding="utf-8")
        evaluator = AgentComparisonEvaluator(
            dispatcher=FakeDispatcher({}),
            llm=ScriptedLLM({}),
            grader=ScriptedGrader(),
            rewriter=ScriptedRewriter({}),
            benchmark_path=self.benchmark_path,
            qrels_path=self.qrels_path,
        )
        with self.assertRaises(AgentEvaluationError):
            evaluator.run(self.session, persist_to_db=False)


class _DummyResponse:
    def __init__(self, headers: Mapping[str, str]) -> None:
        self.headers = dict(headers)


class _DummyAPIError(Exception):
    def __init__(self, code: int, message: str, headers: Mapping[str, str] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.response = _DummyResponse(headers or {})


class TestPhase7DiagnosticsCorrections(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.engine = create_engine("sqlite:///:memory:", future=True)
        Base.metadata.create_all(self.engine)
        SessionLocal = sessionmaker(bind=self.engine, future=True)
        self.session = SessionLocal()
        _seed_sqlite_corpus(self.session)

        self.benchmark_path = self.tmp_path / "benchmark.json"
        self.qrels_path = self.tmp_path / "qrels.json"

    def tearDown(self) -> None:
        self.session.close()
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def test_transient_retry_matrix_429_503_timeout_retry_after_exhausted_and_permanent(self) -> None:
        sleeps: list[float] = []
        mgr = _GeminiCallManager(
            delay_seconds=0.0,
            max_rate_limit_retries=DEFAULT_TRANSIENT_RETRIES,
            backoff_base_seconds=DEFAULT_BACKOFF_BASE_SECONDS,
            max_backoff_seconds=12.0,
            sleep_fn=sleeps.append,
            jitter_fn=lambda: 0.1,
        )
        self.assertEqual(DEFAULT_TRANSIENT_RETRIES, 4)
        self.assertEqual(DEFAULT_BACKOFF_BASE_SECONDS, 2.0)

        # 1. HTTP 429 retries across generate and succeeds
        attempts_429 = {"n": 0}
        def fn_429() -> str:
            attempts_429["n"] += 1
            if attempts_429["n"] <= 2:
                raise LLMError("Gemini API request failed (status=429).")
            return "ok-429"
        self.assertEqual(mgr.invoke("generate", fn_429), "ok-429")
        self.assertEqual(mgr.counts["generate"], 3)
        self.assertEqual(len(mgr.errors), 0)
        # Exponential base=2 with 0.1 jitter -> 2.2, 4.4
        self.assertAlmostEqual(sleeps[0], 2.2)
        self.assertAlmostEqual(sleeps[1], 4.4)

        # 2. HTTP 503 wrapped inside GradingError retries and succeeds
        sleeps.clear()
        attempts_503 = {"n": 0}
        def fn_503() -> str:
            attempts_503["n"] += 1
            if attempts_503["n"] == 1:
                cause = LLMError("Gemini API request failed (status=503).")
                raise GradingError("Evidence grader LLM call failed: Gemini API request failed (status=503).") from cause
            return "ok-503"
        self.assertEqual(mgr.invoke("grade", fn_503), "ok-503")
        self.assertEqual(attempts_503["n"], 2)
        self.assertAlmostEqual(sleeps[0], 2.2)

        # 3. Timeout wrapped inside RewriterError retries and succeeds
        sleeps.clear()
        attempts_to = {"n": 0}
        def fn_timeout() -> str:
            attempts_to["n"] += 1
            if attempts_to["n"] == 1:
                cause = TimeoutError("socket read timed out")
                llm_exc = LLMError("Gemini API request timed out.")
                llm_exc.__cause__ = cause
                raise RewriterError("Query rewriter LLM call failed.") from llm_exc
            return "ok-timeout"
        self.assertEqual(mgr.invoke("rewrite", fn_timeout), "ok-timeout")
        self.assertEqual(attempts_to["n"], 2)

        # 4. Retry-After header respected (takes max of backoff and Retry-After, bounded by max_backoff_seconds)
        sleeps.clear()
        attempts_ra = {"n": 0}
        def fn_retry_after() -> str:
            attempts_ra["n"] += 1
            if attempts_ra["n"] == 1:
                api_err = _DummyAPIError(429, "rate limited", headers={"Retry-After": "9"})
                llm_exc = LLMError("Gemini API request failed (status=429).")
                llm_exc.__cause__ = api_err
                raise llm_exc
            if attempts_ra["n"] == 2:
                api_err = _DummyAPIError(503, "unavailable", headers={"retry-after": "30"})
                llm_exc = LLMError("Gemini API request failed (status=503).")
                llm_exc.__cause__ = api_err
                raise llm_exc
            return "ok-ra"
        self.assertEqual(mgr.invoke("generate", fn_retry_after), "ok-ra")
        self.assertEqual(sleeps, [9.0, 12.0])  # second capped by max_backoff_seconds=12.0

        # 5. Exhausted retries: initial attempt + 4 retries = 5 total attempts, preserves exact exception type
        sleeps.clear()
        mgr.reset_query_counts()
        def fn_exhausted() -> str:
            raise LLMError("Gemini API request failed (status=503).")
        with self.assertRaises(LLMError):
            mgr.invoke("generate", fn_exhausted)
        self.assertEqual(mgr.counts["generate"], 5)
        self.assertEqual(len(sleeps), 4)
        self.assertEqual(len(mgr.errors), 1)

        # 6. Permanent errors MUST NOT be retried (only 1 call, 0 sleeps)
        for perm_exc in (
            LLMConfigurationError("Missing GEMINI_API_KEY"),
            _DummyAPIError(401, "API key invalid"),
            LLMError("Gemini API request failed (status=400)."),
            GradingError("Grader returned malformed JSON: Expecting value"),
        ):
            sleeps.clear()
            mgr.reset_query_counts()
            with self.assertRaises(type(perm_exc)):
                mgr.invoke("grade", lambda e=perm_exc: (_ for _ in ()).throw(e))
            self.assertEqual(mgr.counts["grade"], 1)
            self.assertEqual(sleeps, [])
            self.assertEqual(len(mgr.errors), 1)

    def test_abstention_ok_vs_benchmark_coverage_and_errors_never_counted(self) -> None:
        # Simulate exact Phase 7 agent split: 37 ans ok (35 answered, 2 false abst), 8 ans err,
        # 4 unans ok (4 abstained), 3 unans err = 52 questions.
        records: list[dict[str, Any]] = []
        for idx in range(35):
            records.append({"question_id": f"a_{idx}", "is_answerable": True, "status": "ok", "abstained": False})
        for idx in range(2):
            records.append({"question_id": f"afp_{idx}", "is_answerable": True, "status": "ok", "abstained": True})
        for idx in range(8):
            records.append({"question_id": f"ae_{idx}", "is_answerable": True, "status": "error", "abstained": False})
        for idx in range(4):
            records.append({"question_id": f"u_{idx}", "is_answerable": False, "status": "ok", "abstained": True})
        for idx in range(3):
            records.append({"question_id": f"ue_{idx}", "is_answerable": False, "status": "error", "abstained": True})

        abst = _compute_abstention_metrics(records)
        # Successful-only metrics
        ok_m = abst["successful_evaluation_metrics"]
        self.assertEqual(ok_m["denominator_total_ok"], 41)
        self.assertEqual(ok_m["denominator_unanswerable_ok"], 4)
        self.assertEqual(ok_m["denominator_answerable_ok"], 37)
        self.assertEqual(ok_m["correct_unanswerable_abstentions"], 4)
        self.assertEqual(ok_m["false_abstentions"], 2)
        self.assertEqual(ok_m["answered_answerable_count"], 35)
        self.assertAlmostEqual(ok_m["recall"], 1.0)
        self.assertAlmostEqual(ok_m["precision"], 4 / 6)
        self.assertAlmostEqual(ok_m["f1"], 0.8)
        self.assertAlmostEqual(ok_m["accuracy"], 39 / 41)

        # Benchmark-level coverage (errors NEVER counted as abstentions!)
        cov = abst["benchmark_coverage"]
        self.assertEqual(cov["denominator_benchmark_total"], 52)
        self.assertEqual(cov["denominator_benchmark_unanswerable"], 7)
        self.assertEqual(cov["denominator_benchmark_answerable"], 45)
        self.assertEqual(cov["unanswerable_errors"], 3)
        self.assertEqual(cov["answerable_errors"], 8)
        self.assertAlmostEqual(cov["unanswerable_abstention_coverage"], 4 / 7)
        self.assertAlmostEqual(cov["unanswerable_error_rate"], 3 / 7)
        self.assertAlmostEqual(cov["answerable_answered_coverage"], 35 / 45)
        self.assertAlmostEqual(cov["answerable_error_rate"], 8 / 45)

    def test_paired_comparison_and_completed_with_errors_db_status(self) -> None:
        benchmark = {
            "benchmark_name": "paired_test",
            "questions": [
                {
                    "question_id": "q1",
                    "question": "Q1",
                    "question_type": "factual",
                    "is_answerable": True,
                    "doc_id": "doc_0",
                    "page_number": 2,
                    "expected_answer": "Alpha value 512.",
                },
                {
                    "question_id": "q2",
                    "question": "Q2",
                    "question_type": "technical",
                    "is_answerable": True,
                    "doc_id": "doc_1",
                    "page_number": 4,
                    "expected_answer": "Beta value 64.",
                },
                {
                    "question_id": "q3",
                    "question": "Q3",
                    "question_type": "unanswerable",
                    "is_answerable": False,
                },
            ],
        }
        qrels = {
            "reviewed": True,
            "qrels": [
                {"question_id": "q1", "relevant_chunk_ids": ["c_first_rel"]},
                {"question_id": "q2", "relevant_chunk_ids": ["c_retry_rel"]},
            ],
        }
        self.benchmark_path.write_text(json.dumps(benchmark), encoding="utf-8")
        self.qrels_path.write_text(json.dumps(qrels), encoding="utf-8")

        p1 = _make_passage("c_first_rel", doc_id="doc_0", title="Paper 0", page=2, score=0.9)
        p2 = _make_passage("c_retry_rel", doc_id="doc_1", title="Paper 1", page=4, score=0.9)
        dispatcher = FakeDispatcher({"warmup": [p1], "Q1": [p1], "Q2": [p2], "Q3": []})
        # Cause permanent 401 on Q2 inside grader so agent errors on Q2, while no_agent completes Q1+Q2+Q3!
        grader = ScriptedGrader(
            {"c_first_rel": ("sufficient", "OK")},
            raise_on_first_chunk="c_retry_rel",
        )
        # Override ScriptedGrader to raise permanent error for Q2
        class AuthFailOnQ2Grader(BaseEvidenceGrader):
            def grade(self, question: str, passages: Sequence[RetrievedPassage]) -> EvidenceGradingResult:
                if not passages:
                    return EvidenceGradingResult(grade="insufficient", reason="Empty", relevant_chunk_ids=[])
                if question == "Q2":
                    raise GradingError("401 unauthorized") from _DummyAPIError(401, "unauthorized")
                return EvidenceGradingResult(grade="sufficient", reason="OK", relevant_chunk_ids=[passages[0]["chunk_id"]])

        llm = ScriptedLLM({"Q1": "Alpha value 512 [1].", "Q2": "Beta value 64 [1]."})
        evaluator = AgentComparisonEvaluator(
            dispatcher=dispatcher,
            llm=llm,
            grader=AuthFailOnQ2Grader(),
            rewriter=ScriptedRewriter({"Q3": "Q3 alt", "Q3 alt": "Q3 alt 2"}),
            verifier=CitationVerifier(),
            benchmark_path=self.benchmark_path,
            qrels_path=self.qrels_path,
            timer=FakeClock(),
            sleep_fn=lambda _: None,
        )
        result = evaluator.run(
            self.session,
            run_name="paired_err_run",
            top_k=5,
            candidate_k=10,
            skip_judge=True,
            warmup_query="warmup",
            persist_to_db=True,
        )

        self.assertEqual(result["run_status"], "completed_with_errors")
        db_row = self.session.execute(
            select(EvaluationRun).where(EvaluationRun.run_name == "paired_err_run")
        ).scalar_one()
        self.assertEqual(db_row.status, "completed_with_errors")
        self.assertEqual(len(db_row.metrics["pipelines"]["agent"]["errors"]), 1)

        paired = result["paired_comparison"]
        self.assertTrue(paired["has_pipeline_errors"])
        self.assertEqual(paired["common_ok_question_count"], 2)  # q1 and q3
        self.assertEqual(paired["common_answerable_count"], 1)   # q1 only (q2 excluded)
        self.assertEqual(paired["excluded_question_ids"]["no_agent"], [])
        self.assertEqual(paired["excluded_question_ids"]["agent"], ["q2"])
        self.assertAlmostEqual(paired["no_agent"]["retrieval"]["recall_at_5"], 1.0)
        self.assertAlmostEqual(paired["agent"]["retrieval_final_attempt"]["recall_at_5"], 1.0)
        self.assertAlmostEqual(paired["no_agent"]["answer_quality"]["mean_token_f1_all"], 1.0)

        md = render_agent_eval_markdown_report(result)
        self.assertIn("completed_with_errors", md)
        self.assertIn("Paired Common-Subset Comparison", md)
        self.assertIn("Unanswerable Benchmark Coverage", md)


if __name__ == "__main__":
    unittest.main()
