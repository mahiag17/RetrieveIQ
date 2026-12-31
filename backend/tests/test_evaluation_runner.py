"""Offline unit tests for EvaluationRunner, DB persistence, and run_eval CLI."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from sqlalchemy import event
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.base import Base  # noqa: E402
from app.db.models import Document, DocumentChunk, EvaluationRun  # noqa: E402
from app.db.session import create_db_engine  # noqa: E402
from app.evaluation.qrels import compute_sha256_bytes  # noqa: E402
from app.evaluation.runner import (  # noqa: E402
    EvaluationRunner,
    EvaluationRunnerError,
    render_markdown_report,
)
from app.retrieval.dispatcher import RetrievalDispatcherError  # noqa: E402
from scripts.run_eval import build_parser, main as cli_main  # noqa: E402


def _make_sqlite_factory() -> tuple[Any, sessionmaker[Session]]:
    eng = create_db_engine("sqlite:///:memory:")

    @event.listens_for(eng, "connect")
    def _fk_on(dbapi_conn, _record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(eng)
    return eng, sessionmaker(bind=eng, autoflush=False, autocommit=False, future=True)


class _FakeClock:
    """Deterministic monotonic clock advancing cleanly per call."""

    def __init__(self, warmup_step_s: float = 0.500, query_step_s: float = 0.010) -> None:
        self.now = 100.0
        self.warmup_step_s = warmup_step_s
        self.query_step_s = query_step_s
        self.in_warmup = False
        self._toggle = False

    def __call__(self) -> float:
        # Each _measure_call calls timer() twice: start and end.
        if not self._toggle:
            self._toggle = True
            return self.now
        self._toggle = False
        step = self.warmup_step_s if self.in_warmup else self.query_step_s
        self.now += step
        return self.now


class _FakeStateFlag:
    def __init__(self, attr: str, initial: bool = False) -> None:
        setattr(self, attr, initial)


class _StubDispatcher:
    """Fake RetrievalDispatcher with configurable per-method responses and failure injection."""

    def __init__(
        self,
        *,
        fail_on_method: str | None = None,
        fail_after_calls: int | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_on_method = fail_on_method
        self.fail_after_calls = fail_after_calls

        self.bm25_retriever = _FakeStateFlag("is_built", False)
        self.dense_retriever = type("D", (), {"embedder": _FakeStateFlag("is_loaded", False)})()
        self.reranker = _FakeStateFlag("is_loaded", False)

    def retrieve_unrestricted_for_benchmark(
        self,
        method: str,
        question: str,
        db_session: Any,
        *,
        top_k: int = 10,
        candidate_k: int = 20,
        doc_id: str | None = None,
        trusted_benchmark: bool = True,
    ) -> list[dict[str, Any]]:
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
        method: str,
        question: str,
        db_session: Any,
        *,
        user_id: Any = None,
        top_k: int = 10,
        candidate_k: int = 20,
        doc_id: str | None = None,
    ) -> list[dict[str, Any]]:
        self.calls.append(
            {
                "method": method,
                "question": question,
                "top_k": top_k,
                "candidate_k": candidate_k,
                "doc_id": doc_id,
            }
        )
        if self.fail_after_calls is not None and len(self.calls) >= self.fail_after_calls:
            raise RetrievalDispatcherError("Simulated mid-run dispatcher failure")
        if self.fail_on_method == method:
            raise RetrievalDispatcherError(f"{method} failed")

        # Mark component flags loaded on first call, matching lazy initialization.
        if method == "bm25":
            self.bm25_retriever.is_built = True
        elif method == "dense":
            self.dense_retriever.embedder.is_loaded = True
        elif method == "hybrid":
            self.bm25_retriever.is_built = True
            self.dense_retriever.embedder.is_loaded = True
        elif method == "hybrid_rerank":
            self.bm25_retriever.is_built = True
            self.dense_retriever.embedder.is_loaded = True
            self.reranker.is_loaded = True

        # Warm-up query returns generic passage; answerable/unanswerable return predictable chunks.
        if "unanswerable" in question.lower():
            return [
                {
                    "chunk_id": "att_p0001_c0001",
                    "doc_id": "attention",
                    "document_title": "Attention",
                    "page": 1,
                    "text": "Should never be persisted into evaluation metrics",
                    "score": -2.5 if method == "hybrid_rerank" else 0.35,
                }
            ][:top_k]

        if "encoder" in question.lower():
            # For q_001 (relevant: att_p0001_c0001, att_p0001_c0002):
            # bm25 returns only att_p0001_c0002 at rank 2 -> R@5=0.5, RR=0.5
            # hybrid_rerank returns both at ranks 1 and 2 -> R@5=1.0, RR=1.0
            if method == "bm25":
                pool = [
                    ("dpr_p0003_c0001", "dpr", 3, 12.0),
                    ("att_p0001_c0002", "attention", 1, 9.5),
                ]
            elif method == "dense":
                pool = [
                    ("att_p0001_c0001", "attention", 1, 0.88),
                    ("dpr_p0003_c0001", "dpr", 3, 0.72),
                ]
            elif method == "hybrid":
                pool = [
                    ("att_p0001_c0001", "attention", 1, 0.032),
                    ("att_p0001_c0002", "attention", 1, 0.030),
                ]
            else:
                pool = [
                    ("att_p0001_c0001", "attention", 1, 6.2),
                    ("att_p0001_c0002", "attention", 1, 4.1),
                ]
        else:
            # q_002 (relevant: dpr_p0003_c0001)
            if method == "bm25":
                pool = [("att_p0001_c0001", "attention", 1, 8.0)]
            else:
                pool = [("dpr_p0003_c0001", "dpr", 3, 4.5)]

        return [
            {
                "chunk_id": cid,
                "doc_id": did,
                "document_title": f"Doc {did}",
                "page": pg,
                "text": f"Passage text for {cid} that must not leak into metrics JSON.",
                "score": score,
            }
            for cid, did, pg, score in pool[:top_k]
        ]


def _seed_db_and_files(
    factory: sessionmaker[Session],
    tmpdir: Path,
    *,
    reviewed: bool = True,
) -> tuple[Path, Path]:
    with factory() as session:
        d1 = Document(
            doc_id="attention",
            title="Attention Is All You Need",
            filename="attention.pdf",
            file_path="backend/data/papers/attention.pdf",
            page_count=15,
            status="completed",
        )
        d2 = Document(
            doc_id="dpr",
            title="Dense Passage Retrieval",
            filename="dpr.pdf",
            file_path="backend/data/papers/dpr.pdf",
            page_count=13,
            status="completed",
        )
        session.add_all([d1, d2])
        session.flush()
        session.add_all(
            [
                DocumentChunk(
                    chunk_id="att_p0001_c0001",
                    document_id=d1.id,
                    doc_id="attention",
                    page=1,
                    text="Encoder stack uses N = 6 identical layers.",
                ),
                DocumentChunk(
                    chunk_id="att_p0001_c0002",
                    document_id=d1.id,
                    doc_id="attention",
                    page=1,
                    text="Decoder inserts masked multi-head attention.",
                ),
                DocumentChunk(
                    chunk_id="dpr_p0003_c0001",
                    document_id=d2.id,
                    doc_id="dpr",
                    page=3,
                    text="DPR trains independent BERT question and passage encoders.",
                ),
            ]
        )
        session.commit()

    benchmark = {
        "version": "1.0.0",
        "questions": [
            {
                "question_id": "q_001",
                "question": "How is the Transformer encoder stack structured?",
                "is_answerable": True,
                "question_type": "technical",
                "section": "3.1",
                "expected_answer": "N=6 layers",
                "doc_id": "attention",
                "page_number": 1,
                "supporting_evidence": "Encoder stack uses N = 6 identical layers.",
            },
            {
                "question_id": "q_002",
                "question": "How does DPR train passage representations?",
                "is_answerable": True,
                "question_type": "factual",
                "section": "3.1",
                "expected_answer": "Independent BERT encoders.",
                "doc_id": "dpr",
                "page_number": 3,
                "supporting_evidence": "DPR trains independent BERT question and passage encoders.",
            },
            {
                "question_id": "q_046",
                "question": "What unanswerable question asks about GPT-4?",
                "is_answerable": False,
                "question_type": "unanswerable",
                "unanswerable_reason": "Out of corpus.",
            },
        ],
    }
    bpath = tmpdir / "benchmark.json"
    bpath.write_text(json.dumps(benchmark), encoding="utf-8")
    b_sha = compute_sha256_bytes(bpath.read_bytes())

    qrels = {
        "schema_version": "1.0.0",
        "benchmark_version": "1.0.0",
        "benchmark_sha256": b_sha,
        "validation_status": "manually_audited_and_db_verified" if reviewed else "pending",
        "reviewed": reviewed,
        "qrels": [
            {
                "question_id": "q_001",
                "question_type": "technical",
                "doc_id": "attention",
                "page_number": 1,
                "relevant_chunk_ids": ["att_p0001_c0001", "att_p0001_c0002"],
            },
            {
                "question_id": "q_002",
                "question_type": "factual",
                "doc_id": "dpr",
                "page_number": 3,
                "relevant_chunk_ids": ["dpr_p0003_c0001"],
            },
        ],
    }
    qpath = tmpdir / "benchmark_qrels.json"
    qpath.write_text(json.dumps(qrels), encoding="utf-8")
    return bpath, qpath


class TestEvaluationRunnerAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.engine, self.factory = _make_sqlite_factory()
        self.tmpdir_ctx = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self.tmpdir_ctx.name)
        self.bpath, self.qpath = _seed_db_and_files(self.factory, self.tmpdir, reviewed=True)

    def tearDown(self) -> None:
        self.tmpdir_ctx.cleanup()
        self.engine.dispose()

    def test_runner_evaluates_all_four_methods_fairly_and_persists(self) -> None:
        dispatcher = _StubDispatcher()
        clock_idx = 0

        # Warm-up calls run once per method (1), followed by 3 repetitions * 3 questions (9).
        # Give warm-ups distinct duration (500ms) and steady-state queries 10ms each.
        timestamps: list[float] = []
        current = 0.0
        for _method_idx in range(4):
            # 1 warmup call (start, end)
            timestamps.append(current)
            current += 0.500
            timestamps.append(current)
            # 3 reps * 3 questions = 9 steady-state calls
            for _ in range(9):
                timestamps.append(current)
                current += 0.010
                timestamps.append(current)

        def fake_timer() -> float:
            nonlocal clock_idx
            val = timestamps[clock_idx]
            clock_idx += 1
            return val

        runner = EvaluationRunner(
            dispatcher=dispatcher,
            benchmark_path=self.bpath,
            qrels_path=self.qpath,
            timer=fake_timer,
        )

        with self.factory() as session:
            result = runner.run(
                session,
                run_name="unit_test_eval",
                top_k=10,
                candidate_k=20,
                repetitions=3,
                warmup_runs=1,
            )

            # Confirm all 4 methods executed and never used doc_id filtering.
            self.assertEqual(
                list(result["methods"].keys()),
                ["bm25", "dense", "hybrid", "hybrid_rerank"],
            )
            self.assertTrue(all(call["doc_id"] is None for call in dispatcher.calls))
            self.assertTrue(all(call["top_k"] == 10 for call in dispatcher.calls))
            self.assertTrue(all(call["candidate_k"] == 20 for call in dispatcher.calls))

            # Verify BM25 vs hybrid_rerank metrics (q_001 + q_002 answerable only, q_046 excluded).
            bm25_m = result["methods"]["bm25"]["metrics"]
            self.assertEqual(bm25_m["count"], 2)
            # q_001: R@5=0.5, RR=0.5; q_002: R@5=0.0, RR=0.0 -> mean=0.25
            self.assertAlmostEqual(bm25_m["recall_at_5"], 0.25)
            self.assertAlmostEqual(bm25_m["recall_at_10"], 0.25)
            self.assertAlmostEqual(bm25_m["mrr_at_10"], 0.25)

            hr_m = result["methods"]["hybrid_rerank"]["metrics"]
            self.assertEqual(hr_m["count"], 2)
            self.assertAlmostEqual(hr_m["recall_at_5"], 1.0)
            self.assertAlmostEqual(hr_m["hit_at_5"], 1.0)
            self.assertAlmostEqual(hr_m["mrr_at_10"], 1.0)

            # Verify warmup isolation and cold-start attribution accuracy:
            # dense loads BGE cold; hybrid reuses already-loaded BGE + builds/reuses BM25.
            self.assertAlmostEqual(
                result["methods"]["bm25"]["warmup"]["first_warmup_ms"], 500.0
            )
            self.assertEqual(
                result["methods"]["bm25"]["warmup"]["classification"],
                "cold_bm25_index_build",
            )
            self.assertEqual(
                result["methods"]["dense"]["warmup"]["classification"],
                "cold_bge_model_load",
            )
            self.assertEqual(
                result["methods"]["hybrid"]["warmup"]["classification"],
                "already_loaded_components",
            )
            self.assertFalse(result["methods"]["hybrid"]["warmup"]["included_cold_start"])
            self.assertEqual(
                result["methods"]["hybrid_rerank"]["warmup"]["classification"],
                "cold_cross_encoder_load_only",
            )

            # Steady-state latency must equal 10ms, NOT 500ms warmup.
            hr_lat = result["methods"]["hybrid_rerank"]["latency"]["all_queries_ms"]
            self.assertEqual(hr_lat["count"], 9)
            self.assertAlmostEqual(hr_lat["mean_ms"], 10.0)
            self.assertAlmostEqual(hr_lat["p50_ms"], 10.0)
            self.assertAlmostEqual(hr_lat["p95_ms"], 10.0)

            # Verify unanswerable question diagnostics stored separately & no text persisted.
            unans = result["methods"]["hybrid_rerank"]["unanswerable_diagnostics"]
            self.assertEqual(unans["question_count"], 1)
            self.assertEqual(unans["top1_score_stats"]["count"], 1)
            self.assertAlmostEqual(unans["top1_score_stats"]["max"], -2.5)
            self.assertAlmostEqual(unans["answerable_top1_score_stats"]["min"], 4.5)

            serialized = json.dumps(result)
            self.assertNotIn("Passage text for", serialized)
            self.assertNotIn("Should never be persisted", serialized)

            # Verify DB EvaluationRun record persisted cleanly.
            saved_runs = session.query(EvaluationRun).all()
            self.assertEqual(len(saved_runs), 1)
            self.assertEqual(saved_runs[0].run_name, "unit_test_eval")
            self.assertEqual(saved_runs[0].status, "completed")
            self.assertEqual(
                saved_runs[0].metrics["methods"]["hybrid_rerank"]["metrics"]["mrr_at_10"],
                1.0,
            )

            # Verify Markdown report renders all required metric columns.
            md = render_markdown_report(result)
            for header in ("Recall@5", "Recall@10", "Hit@5", "Hit@10", "MRR@10", "Avg (ms)", "P50 (ms)", "P95 (ms)"):
                self.assertIn(header, md)
            self.assertIn("not** a general-purpose", md)

    def test_unreviewed_qrels_and_sha_mismatch_raise_error(self) -> None:
        unreviewed_qpath = self.tmpdir / "unreviewed_qrels.json"
        q_data = json.loads(self.qpath.read_text(encoding="utf-8"))
        q_data["reviewed"] = False
        unreviewed_qpath.write_text(json.dumps(q_data), encoding="utf-8")

        runner = EvaluationRunner(
            dispatcher=_StubDispatcher(),
            benchmark_path=self.bpath,
            qrels_path=unreviewed_qpath,
            require_reviewed_qrels=True,
        )
        with self.factory() as session:
            with self.assertRaises(EvaluationRunnerError):
                runner.run(session, methods=["bm25"], repetitions=1, warmup_runs=0)

            # Test SHA mismatch detection.
            q_data["reviewed"] = True
            q_data["benchmark_sha256"] = "0" * 64
            unreviewed_qpath.write_text(json.dumps(q_data), encoding="utf-8")
            with self.assertRaises(EvaluationRunnerError):
                runner.run(session, methods=["bm25"], repetitions=1, warmup_runs=0)

        # CLI should return non-zero exit code when validation fails.
        bad_exit = cli_main(
            [
                "--methods", "bm25",
                "--benchmark", str(self.bpath),
                "--qrels", str(unreviewed_qpath),
            ],
            session_factory=self.factory,
            runner_factory=lambda **kw: EvaluationRunner(dispatcher=_StubDispatcher(), **kw),
        )
        self.assertEqual(bad_exit, 1)

    def test_failure_marks_evaluation_run_failed_in_database(self) -> None:
        failing_dispatcher = _StubDispatcher(fail_after_calls=4)
        runner = EvaluationRunner(
            dispatcher=failing_dispatcher,
            benchmark_path=self.bpath,
            qrels_path=self.qpath,
        )

        with self.factory() as session:
            with self.assertRaises(EvaluationRunnerError):
                runner.run(
                    session,
                    run_name="failing_run",
                    methods=["bm25"],
                    repetitions=2,
                    warmup_runs=1,
                    persist_to_db=True,
                )

            rows = session.query(EvaluationRun).all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].run_name, "failing_run")
            self.assertEqual(rows[0].status, "failed")
            self.assertIn("error", rows[0].metrics)
            self.assertIn("Simulated mid-run dispatcher failure", rows[0].metrics["error"]["message"])

    def test_cli_arguments_persistence_and_dry_run(self) -> None:
        parser = build_parser()
        parsed = parser.parse_args(
            ["--methods", "bm25", "hybrid", "--top-k", "10", "--repetitions", "3", "--dry-run"]
        )
        self.assertEqual(parsed.methods, ["bm25", "hybrid"])
        self.assertEqual(parsed.top_k, 10)
        self.assertEqual(parsed.repetitions, 3)
        self.assertTrue(parsed.dry_run)

        report_out = self.tmpdir / "report.md"

        def fake_runner_factory(**kwargs: Any) -> EvaluationRunner:
            return EvaluationRunner(dispatcher=_StubDispatcher(), **kwargs)

        # Dry run writes neither DB rows nor report file.
        exit_code = cli_main(
            [
                "--methods", "bm25", "dense",
                "--top-k", "10",
                "--repetitions", "2",
                "--warmup-runs", "1",
                "--benchmark", str(self.bpath),
                "--qrels", str(self.qpath),
                "--output", str(report_out),
                "--dry-run",
            ],
            session_factory=self.factory,
            runner_factory=fake_runner_factory,
        )
        self.assertEqual(exit_code, 0)
        self.assertFalse(report_out.exists())
        with self.factory() as s:
            self.assertEqual(s.query(EvaluationRun).count(), 0)

        # Full run persists to DB and writes Markdown report.
        exit_code_full = cli_main(
            [
                "--run-name", "cli_test_run",
                "--methods", "bm25", "hybrid_rerank",
                "--top-k", "10",
                "--candidate-k", "20",
                "--repetitions", "3",
                "--warmup-runs", "1",
                "--include-recall-20",
                "--benchmark", str(self.bpath),
                "--qrels", str(self.qpath),
                "--output", str(report_out),
            ],
            session_factory=self.factory,
            runner_factory=fake_runner_factory,
        )
        self.assertEqual(exit_code_full, 0)
        self.assertTrue(report_out.exists())
        report_text = report_out.read_text(encoding="utf-8")
        self.assertIn("cli_test_run", report_text)
        self.assertIn("Recall@20", report_text)
        with self.factory() as s:
            runs = s.query(EvaluationRun).all()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0].status, "completed")
            self.assertEqual(runs[0].metrics["config"]["methods"], ["bm25", "hybrid_rerank"])
            self.assertEqual(runs[0].metrics["config"]["top_k"], 20)


if __name__ == "__main__":
    unittest.main()
