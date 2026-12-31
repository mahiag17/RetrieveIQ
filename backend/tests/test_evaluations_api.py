"""Focused Stage 6 API tests for read-only Evaluation Results endpoints."""

from __future__ import annotations

import secrets
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import event, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.auth import create_access_token, hash_password  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import EvaluationRun, User  # noqa: E402
from app.db.session import SessionLocal, check_database_connection, create_db_engine, get_db  # noqa: E402
from app.main import create_app  # noqa: E402
from app.services.evaluations import (  # noqa: E402
    get_evaluation_summary,
    list_evaluation_runs,
)


def _make_phase6_metrics_without_per_question() -> dict:
    return {
        "schema_version": "1.0.0",
        "run_name": "phase6_aggregate_only",
        "evaluated_at": "2026-12-24T08:00:00+00:00",
        "benchmark_version": "1.0.0",
        "qrels_reviewed": True,
        "corpus": {"documents": 9, "chunks": 2008},
        "counts": {"answerable": 45, "unanswerable": 7, "relevant_chunk_ids": 71},
        "config": {
            "methods": ["bm25", "dense"],
            "top_k": 10,
            "candidate_k": 20,
            "gemini_called": False,
        },
        "methods": {
            "bm25": {
                "method": "bm25",
                "metrics": {"count": 45, "recall_at_5": 0.6426, "recall_at_10": 0.7426, "mrr_at_10": 0.6203},
                "latency": {"all_queries_ms": {"mean_ms": 19.83, "p50_ms": 18.63, "p95_ms": 28.54}},
                "warmup": {"first_warmup_ms": 156.8, "classification": "cold_bm25_index_build"},
                "unanswerable_diagnostics": {"question_count": 7},
            },
            "dense": {
                "method": "dense",
                "metrics": {"count": 45, "recall_at_5": 0.6481, "recall_at_10": 0.7704, "mrr_at_10": 0.5702},
                "latency": {"all_queries_ms": {"mean_ms": 46.56, "p50_ms": 42.46, "p95_ms": 69.26}},
                "warmup": {"first_warmup_ms": 52895.1, "classification": "cold_bge_model_load"},
            },
        },
        "custom_phase6_note": "preserved_unknown_field",
    }


def _make_phase6_metrics_with_per_question() -> dict:
    base = _make_phase6_metrics_without_per_question()
    base["methods"]["bm25"]["per_question"] = [
        {
            "question_id": "q_001",
            "question_type": "factual",
            "expected_doc_id": "attention_is_all_you_need",
            "expected_page": 5,
            "recall_at_10": 1.0,
            "mean_latency_ms": 12.4,
        },
        {
            "question_id": "q_002",
            "question_type": "conceptual",
            "expected_doc_id": "bert",
            "expected_page": 2,
            "recall_at_10": 0.5,
            "mean_latency_ms": 14.1,
        },
    ]
    base["methods"]["bm25"]["unanswerable_diagnostics"]["per_question"] = [
        {
            "question_id": "q_046",
            "question_type": "unanswerable",
            "top1_score": 15.2,
            "mean_latency_ms": 11.0,
        }
    ]
    base["methods"]["dense"]["per_question"] = [
        {
            "question_id": "q_001",
            "question_type": "factual",
            "expected_doc_id": "attention_is_all_you_need",
            "expected_page": 5,
            "recall_at_10": 1.0,
            "mean_latency_ms": 40.2,
        },
        {
            "question_id": "q_002",
            "question_type": "conceptual",
            "expected_doc_id": "bert",
            "expected_page": 2,
            "recall_at_10": 1.0,
            "mean_latency_ms": 42.8,
        },
    ]
    base["methods"]["dense"]["unanswerable_diagnostics"] = {
        "question_count": 1,
        "per_question": [
            {
                "question_id": "q_046",
                "question_type": "unanswerable",
                "top1_score": 0.71,
                "mean_latency_ms": 38.5,
            }
        ],
    }
    return base


def _make_phase7_metrics() -> dict:
    return {
        "schema_version": "1.0.0",
        "phase": "phase7_agent_vs_baseline",
        "run_name": "phase7_test_run",
        "run_status": "completed",
        "evaluated_at": "2026-12-25T06:27:02+00:00",
        "benchmark_version": "1.0.0",
        "qrels_reviewed": True,
        "corpus": {"documents": 9, "chunks": 2008},
        "counts": {"total_questions": 3, "answerable": 2, "unanswerable": 1, "relevant_chunk_ids": 3},
        "warmup": {"warmup_query": "test", "first_warmup_ms": 1200.0},
        "config": {
            "retrieval_method": "hybrid_rerank",
            "top_k": 10,
            "candidate_k": 20,
            "max_retries": 2,
            "gemini_model": "gemini-2.5-flash",
            "skip_judge": True,
        },
        "pipelines": {
            "no_agent": {
                "pipeline": "no_agent",
                "total_questions": 3,
                "completed_questions": 3,
                "error_count": 0,
                "errors": [],
                "retrieval_final_attempt": {"count": 2, "recall_at_5": 0.75, "recall_at_10": 0.85, "mrr_at_10": 0.65},
                "answer_quality": {"mean_token_f1_all": 0.46},
                "citation_quality": {"valid_citation_rate": 1.0},
                "abstention_quality": {"abstention_f1": 0.93},
                "latency": {"total_ms": {"mean_ms": 3716.5}},
                "gemini_cost": {"total_calls": 3},
                "per_question": [
                    {
                        "question_id": "q_001",
                        "question_type": "factual",
                        "is_answerable": True,
                        "expected_doc_id": "attention_is_all_you_need",
                        "expected_page": 5,
                        "status": "ok",
                        "abstained": False,
                        "total_latency_ms": 3100.0,
                    },
                    {
                        "question_id": "q_002",
                        "question_type": "technical",
                        "is_answerable": True,
                        "expected_doc_id": "dpr",
                        "expected_page": 3,
                        "status": "ok",
                        "abstained": False,
                        "total_latency_ms": 4000.0,
                    },
                    {
                        "question_id": "q_046",
                        "question_type": "unanswerable",
                        "is_answerable": False,
                        "expected_doc_id": None,
                        "expected_page": None,
                        "status": "ok",
                        "abstained": True,
                        "total_latency_ms": 2900.0,
                    },
                ],
            },
            "agent": {
                "pipeline": "agent",
                "total_questions": 3,
                "completed_questions": 3,
                "error_count": 0,
                "errors": [],
                "retrieval_final_attempt": {"count": 2, "recall_at_5": 0.80, "recall_at_10": 0.90, "mrr_at_10": 0.70},
                "retrieval_cumulative_pool": {"count": 2, "recall_at_10": 0.90, "full_pool_recall": 0.95},
                "answer_quality": {"mean_token_f1_all": 0.49},
                "citation_quality": {"valid_citation_rate": 1.0},
                "abstention_quality": {"abstention_f1": 0.95},
                "agent_retry_diagnostics": {"answerable_first_pass_sufficiency_rate": 0.85},
                "latency": {"total_ms": {"mean_ms": 9313.1}},
                "gemini_cost": {"total_calls": 8},
                "extra_pipeline_metric": {"preserved": True},
                "per_question": [
                    {
                        "question_id": "q_001",
                        "question_type": "factual",
                        "is_answerable": True,
                        "expected_doc_id": "attention_is_all_you_need",
                        "expected_page": 5,
                        "status": "ok",
                        "abstained": False,
                        "agent": {"retry_count": 0, "evidence_grade": "sufficient"},
                        "total_latency_ms": 8200.0,
                    },
                    {
                        "question_id": "q_002",
                        "question_type": "technical",
                        "is_answerable": True,
                        "expected_doc_id": "dpr",
                        "expected_page": 3,
                        "status": "ok",
                        "abstained": False,
                        "agent": {"retry_count": 1, "evidence_grade": "sufficient"},
                        "total_latency_ms": 11500.0,
                    },
                    {
                        "question_id": "q_046",
                        "question_type": "unanswerable",
                        "is_answerable": False,
                        "expected_doc_id": None,
                        "expected_page": None,
                        "status": "ok",
                        "abstained": True,
                        "agent": {"retry_count": 2, "evidence_grade": "insufficient"},
                        "total_latency_ms": 9100.0,
                    },
                ],
            },
        },
        "paired_comparison": {
            "has_pipeline_errors": False,
            "common_ok_question_count": 3,
            "common_answerable_count": 2,
            "common_unanswerable_count": 1,
            "no_agent": {"retrieval": {"recall_at_10": 0.85}},
            "agent": {"retrieval_final_attempt": {"recall_at_10": 0.90}},
        },
    }


class TestEvaluationsAPI(unittest.TestCase):
    """Verify read-only Evaluation Results endpoints and Phase 6/7 compatibility."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "evaluations.db"
        self.engine = create_db_engine(f"sqlite:///{self.db_path}")

        @event.listens_for(self.engine, "connect")
        def _enable_sqlite_fks(dbapi_connection, _record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self.SessionFactory = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )
        self.settings = Settings(
            _env_file=None,
            app_env="test",
            jwt_secret_key=secrets.token_urlsafe(48),
        )
        with self.SessionFactory() as db:
            self.user = User(
                email="eval-reader@retrieveiq.local",
                password_hash=hash_password("EvalPass123!"),
                is_active=True,
                role="user",
                token_version=0,
            )
            db.add(self.user)
            db.commit()
            db.refresh(self.user)
        token, _ = create_access_token(
            user_id=self.user.id,
            token_version=0,
            settings=self.settings,
        )
        self.auth_headers = {"Authorization": f"Bearer {token}"}

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _make_client(self, *, authenticated: bool = True) -> TestClient:
        app = create_app()

        def _override_db():
            db = self.SessionFactory()
            try:
                yield db
            except Exception:
                db.rollback()
                raise
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_settings] = lambda: self.settings
        return TestClient(app, headers=self.auth_headers if authenticated else {})

    def _seed_run(
        self,
        *,
        run_name: str,
        status: str,
        metrics: dict,
        created_at: datetime,
    ) -> uuid.UUID:
        run_id = uuid.uuid4()
        with self.SessionFactory() as db:
            db.add(
                EvaluationRun(
                    id=run_id,
                    run_name=run_name,
                    status=status,
                    metrics=metrics,
                    created_at=created_at,
                )
            )
            db.commit()
        return run_id

    def test_list_pagination_status_filtering_and_compact_payloads(self) -> None:
        t0 = datetime(2026, 12, 24, 8, 0, tzinfo=timezone.utc)
        p6_id = self._seed_run(
            run_name="phase6_baseline",
            status="completed",
            metrics=_make_phase6_metrics_without_per_question(),
            created_at=t0,
        )
        failed_id = self._seed_run(
            run_name="phase7_failed",
            status="failed",
            metrics={"phase": "phase7_agent_vs_baseline", "config": {"top_k": 10}, "error": {"message": "boom"}},
            created_at=t0 + timedelta(hours=1),
        )
        p7_id = self._seed_run(
            run_name="phase7_complete",
            status="completed",
            metrics=_make_phase7_metrics(),
            created_at=t0 + timedelta(hours=2),
        )

        client = self._make_client()

        page1 = client.get("/evaluations?limit=2&offset=0")
        self.assertEqual(page1.status_code, 200)
        body1 = page1.json()
        self.assertEqual(body1["total"], 3)
        self.assertEqual(body1["limit"], 2)
        self.assertEqual(body1["offset"], 0)
        self.assertEqual([item["id"] for item in body1["items"]], [str(p7_id), str(failed_id)])

        # Newest Phase 7 run reports pipelines, config, paired/per-question flags, without per-question rows.
        p7_item = body1["items"][0]
        self.assertEqual(p7_item["run_format"], "phase7")
        self.assertEqual(p7_item["methods"], [])
        self.assertEqual(p7_item["pipelines"], ["no_agent", "agent"])
        self.assertTrue(p7_item["has_paired_comparison"])
        self.assertTrue(p7_item["has_per_question"])
        self.assertNotIn("per_question", p7_item)

        page2 = client.get("/evaluations?limit=2&offset=2")
        self.assertEqual(page2.status_code, 200)
        body2 = page2.json()
        self.assertEqual(body2["total"], 3)
        self.assertEqual(len(body2["items"]), 1)
        self.assertEqual(body2["items"][0]["id"], str(p6_id))
        self.assertEqual(body2["items"][0]["run_format"], "phase6")
        self.assertEqual(body2["items"][0]["methods"], ["bm25", "dense"])
        self.assertFalse(body2["items"][0]["has_per_question"])

        # Status filtering
        completed = client.get("/evaluations?status=completed")
        self.assertEqual(completed.status_code, 200)
        self.assertEqual(completed.json()["total"], 2)
        failed = client.get("/evaluations?status=failed")
        self.assertEqual(failed.status_code, 200)
        self.assertEqual(failed.json()["total"], 1)
        self.assertEqual(failed.json()["items"][0]["id"], str(failed_id))

        # Invalid pagination and blank status filter
        self.assertEqual(client.get("/evaluations?limit=0").status_code, 422)
        self.assertEqual(client.get("/evaluations?limit=101").status_code, 422)
        self.assertEqual(client.get("/evaluations?offset=-1").status_code, 422)
        self.assertEqual(client.get("/evaluations?status=%20%20").status_code, 422)

    def test_get_detail_preserves_phase6_and_phase7_formats_and_404_unknown(self) -> None:
        t0 = datetime(2026, 12, 24, 8, 0, tzinfo=timezone.utc)
        p6_metrics = _make_phase6_metrics_without_per_question()
        p7_metrics = _make_phase7_metrics()

        p6_id = self._seed_run(run_name="p6_run", status="completed", metrics=p6_metrics, created_at=t0)
        p7_id = self._seed_run(run_name="p7_run", status="completed", metrics=p7_metrics, created_at=t0)

        client = self._make_client()

        r6 = client.get(f"/evaluations/{p6_id}")
        self.assertEqual(r6.status_code, 200)
        d6 = r6.json()
        self.assertEqual(d6["run_format"], "phase6")
        self.assertEqual(d6["config"]["top_k"], 10)
        self.assertEqual(d6["metrics"]["methods"]["bm25"]["metrics"]["recall_at_5"], 0.6426)
        self.assertEqual(d6["metrics"]["custom_phase6_note"], "preserved_unknown_field")

        r7 = client.get(f"/evaluations/{p7_id}")
        self.assertEqual(r7.status_code, 200)
        d7 = r7.json()
        self.assertEqual(d7["run_format"], "phase7")
        self.assertIn("pipelines", d7["metrics"])
        self.assertIn("paired_comparison", d7["metrics"])
        self.assertEqual(len(d7["metrics"]["pipelines"]["agent"]["per_question"]), 3)

        missing_id = uuid.uuid4()
        self.assertEqual(client.get(f"/evaluations/{missing_id}").status_code, 404)
        self.assertEqual(client.get(f"/evaluations/{missing_id}/summary").status_code, 404)
        self.assertEqual(client.get(f"/evaluations/{missing_id}/questions").status_code, 404)
        self.assertEqual(client.get("/evaluations/not-a-uuid").status_code, 422)
        self.assertEqual(client.get("/evaluations/not-a-uuid/summary").status_code, 422)
        self.assertEqual(client.get("/evaluations/not-a-uuid/questions").status_code, 422)

    def test_summary_phase6_methods_phase7_pipelines_paired_and_incomplete_metrics(self) -> None:
        t0 = datetime(2026, 12, 24, 8, 0, tzinfo=timezone.utc)
        p6_id = self._seed_run(
            run_name="p6_with_pq",
            status="completed",
            metrics=_make_phase6_metrics_with_per_question(),
            created_at=t0,
        )
        p7_id = self._seed_run(
            run_name="p7_complete",
            status="completed",
            metrics=_make_phase7_metrics(),
            created_at=t0,
        )
        empty_id = self._seed_run(
            run_name="pending_empty",
            status="pending",
            metrics={},
            created_at=t0,
        )
        partial_p7_id = self._seed_run(
            run_name="partial_p7",
            status="completed_with_errors",
            metrics={
                "pipelines": {
                    "agent": {
                        "completed_questions": 2,
                        # Missing latency, citation_quality, paired_comparison
                    }
                }
            },
            created_at=t0,
        )

        client = self._make_client()

        # Phase 6 summary preserves methods and strips bulky per_question arrays.
        s6 = client.get(f"/evaluations/{p6_id}/summary")
        self.assertEqual(s6.status_code, 200)
        b6 = s6.json()
        self.assertEqual(b6["run_format"], "phase6")
        self.assertIsNotNone(b6["methods"])
        self.assertIsNone(b6["pipelines"])
        self.assertIsNone(b6["paired_comparison"])
        self.assertEqual(b6["methods"]["bm25"]["metrics"]["recall_at_10"], 0.7426)
        self.assertNotIn("per_question", b6["methods"]["bm25"])
        self.assertNotIn("per_question", b6["methods"]["bm25"]["unanswerable_diagnostics"])
        self.assertEqual(b6["extra_metrics"]["custom_phase6_note"], "preserved_unknown_field")

        # Phase 7 summary preserves pipelines, extra pipeline fields, and paired_comparison.
        s7 = client.get(f"/evaluations/{p7_id}/summary")
        self.assertEqual(s7.status_code, 200)
        b7 = s7.json()
        self.assertEqual(b7["run_format"], "phase7")
        self.assertIsNone(b7["methods"])
        self.assertIn("no_agent", b7["pipelines"])
        self.assertIn("agent", b7["pipelines"])
        self.assertNotIn("per_question", b7["pipelines"]["no_agent"])
        self.assertNotIn("per_question", b7["pipelines"]["agent"])
        self.assertEqual(b7["pipelines"]["agent"]["extra_pipeline_metric"], {"preserved": True})
        self.assertEqual(b7["paired_comparison"]["common_ok_question_count"], 3)

        # Incomplete/empty metrics never raise errors or fabricate missing metrics across endpoints.
        s_empty = client.get(f"/evaluations/{empty_id}/summary")
        self.assertEqual(s_empty.status_code, 200)
        be = s_empty.json()
        self.assertEqual(be["run_format"], "unknown")
        self.assertIsNone(be["methods"])
        self.assertIsNone(be["pipelines"])
        self.assertIsNone(be["paired_comparison"])
        self.assertEqual(be["config"], {})

        d_empty = client.get(f"/evaluations/{empty_id}")
        self.assertEqual(d_empty.status_code, 200)
        self.assertEqual(d_empty.json()["run_format"], "unknown")
        self.assertEqual(d_empty.json()["metrics"], {})

        q_empty = client.get(f"/evaluations/{empty_id}/questions")
        self.assertEqual(q_empty.status_code, 200)
        self.assertFalse(q_empty.json()["available"])
        self.assertEqual(q_empty.json()["items"], [])
        self.assertEqual(q_empty.json()["total"], 0)

        s_partial = client.get(f"/evaluations/{partial_p7_id}/summary")
        self.assertEqual(s_partial.status_code, 200)
        bp = s_partial.json()
        self.assertEqual(bp["run_format"], "phase7")
        self.assertEqual(bp["pipelines"]["agent"]["completed_questions"], 2)
        self.assertIsNone(bp["pipelines"]["agent"]["latency"])
        self.assertIsNone(bp["pipelines"]["agent"]["citation_quality"])
        self.assertIsNone(bp["paired_comparison"])

    def test_questions_endpoint_phase7_pagination_filtering_and_phase6_unavailable_handling(self) -> None:
        t0 = datetime(2026, 12, 24, 8, 0, tzinfo=timezone.utc)
        p6_no_pq_id = self._seed_run(
            run_name="p6_no_pq",
            status="completed",
            metrics=_make_phase6_metrics_without_per_question(),
            created_at=t0,
        )
        p6_with_pq_id = self._seed_run(
            run_name="p6_with_pq",
            status="completed",
            metrics=_make_phase6_metrics_with_per_question(),
            created_at=t0,
        )
        p7_id = self._seed_run(
            run_name="p7_run",
            status="completed",
            metrics=_make_phase7_metrics(),
            created_at=t0,
        )
        p7_top_level_pq_id = self._seed_run(
            run_name="p7_top_level_pq",
            status="completed",
            metrics={
                "phase": "phase7_custom",
                "per_question": [
                    {"question_id": "q_010", "is_answerable": True, "score": 0.9},
                    {"question_id": "q_047", "is_answerable": False, "abstained": True},
                ],
            },
            created_at=t0,
        )

        client = self._make_client()

        # Phase 6 without per-question data returns 200 with clear documented availability=False.
        q_unavail = client.get(f"/evaluations/{p6_no_pq_id}/questions")
        self.assertEqual(q_unavail.status_code, 200)
        uq = q_unavail.json()
        self.assertEqual(uq["run_format"], "phase6")
        self.assertFalse(uq["available"])
        self.assertEqual(uq["items"], [])
        self.assertEqual(uq["total"], 0)
        self.assertIn("Phase 6", uq["message"])

        # Phase 7 pagination & filters
        q7_p1 = client.get(f"/evaluations/{p7_id}/questions?limit=2&offset=0")
        self.assertEqual(q7_p1.status_code, 200)
        b7_1 = q7_p1.json()
        self.assertTrue(b7_1["available"])
        self.assertEqual(b7_1["total"], 3)
        self.assertEqual(len(b7_1["items"]), 2)
        self.assertEqual([i["question_id"] for i in b7_1["items"]], ["q_001", "q_002"])
        self.assertIn("no_agent", b7_1["items"][0]["pipelines"])
        self.assertIn("agent", b7_1["items"][0]["pipelines"])

        q7_p2 = client.get(f"/evaluations/{p7_id}/questions?limit=2&offset=2")
        self.assertEqual(q7_p2.status_code, 200)
        self.assertEqual([i["question_id"] for i in q7_p2.json()["items"]], ["q_046"])

        q7_agent_only = client.get(f"/evaluations/{p7_id}/questions?pipeline=agent&is_answerable=true")
        self.assertEqual(q7_agent_only.status_code, 200)
        agent_items = q7_agent_only.json()["items"]
        self.assertEqual(q7_agent_only.json()["total"], 2)
        self.assertEqual(list(agent_items[0]["pipelines"].keys()), ["agent"])

        # Top-level per_question list format preserved verbatim.
        q_top = client.get(f"/evaluations/{p7_top_level_pq_id}/questions?is_answerable=false")
        self.assertEqual(q_top.status_code, 200)
        self.assertTrue(q_top.json()["available"])
        self.assertEqual(q_top.json()["total"], 1)
        self.assertEqual(q_top.json()["items"][0]["question_id"], "q_047")
        self.assertTrue(q_top.json()["items"][0]["abstained"])

        # Phase 6 run that DOES store per-method diagnostics groups all methods and supports ?method= filtering.
        q6_all = client.get(f"/evaluations/{p6_with_pq_id}/questions")
        self.assertEqual(q6_all.status_code, 200)
        b6_all = q6_all.json()
        self.assertTrue(b6_all["available"])
        self.assertEqual(b6_all["total"], 3)
        self.assertEqual([i["question_id"] for i in b6_all["items"]], ["q_001", "q_002", "q_046"])
        self.assertEqual(sorted(b6_all["items"][0]["methods"].keys()), ["bm25", "dense"])
        self.assertIsNone(b6_all["items"][0]["pipelines"])

        q6_dense = client.get(f"/evaluations/{p6_with_pq_id}/questions?method=dense&is_answerable=true")
        self.assertEqual(q6_dense.status_code, 200)
        b6_dense = q6_dense.json()
        self.assertTrue(b6_dense["available"])
        self.assertEqual(b6_dense["total"], 2)
        self.assertEqual(list(b6_dense["items"][0]["methods"].keys()), ["dense"])

        # Non-matching pipeline or method filters return empty result sets without error.
        q_no_pipe = client.get(f"/evaluations/{p7_id}/questions?pipeline=nonexistent")
        self.assertEqual(q_no_pipe.status_code, 200)
        self.assertTrue(q_no_pipe.json()["available"])
        self.assertEqual(q_no_pipe.json()["total"], 0)
        self.assertEqual(q_no_pipe.json()["items"], [])

        q_no_method = client.get(f"/evaluations/{p6_with_pq_id}/questions?method=nonexistent")
        self.assertEqual(q_no_method.status_code, 200)
        self.assertTrue(q_no_method.json()["available"])
        self.assertEqual(q_no_method.json()["total"], 0)
        self.assertEqual(q_no_method.json()["items"], [])

        # Invalid pagination / blank filters
        self.assertEqual(client.get(f"/evaluations/{p7_id}/questions?limit=0").status_code, 422)
        self.assertEqual(client.get(f"/evaluations/{p7_id}/questions?offset=-1").status_code, 422)
        self.assertEqual(client.get(f"/evaluations/{p7_id}/questions?pipeline=%20").status_code, 422)

    def test_read_only_enforcement_openapi_and_db_error_handling(self) -> None:
        t0 = datetime(2026, 12, 24, 8, 0, tzinfo=timezone.utc)
        run_id = self._seed_run(
            run_name="read_only_check",
            status="completed",
            metrics=_make_phase7_metrics(),
            created_at=t0,
        )
        client = self._make_client()

        self.assertEqual(client.post("/evaluations", json={}).status_code, 405)
        self.assertEqual(client.put(f"/evaluations/{run_id}", json={}).status_code, 405)
        self.assertEqual(client.patch(f"/evaluations/{run_id}", json={}).status_code, 405)
        self.assertEqual(client.delete(f"/evaluations/{run_id}").status_code, 405)
        self.assertEqual(client.post(f"/evaluations/{run_id}/summary", json={}).status_code, 405)
        self.assertEqual(client.delete(f"/evaluations/{run_id}/summary").status_code, 405)
        self.assertEqual(client.post(f"/evaluations/{run_id}/questions", json={}).status_code, 405)
        self.assertEqual(client.delete(f"/evaluations/{run_id}/questions").status_code, 405)

        # GET requests leave stored row untouched.
        _ = client.get("/evaluations")
        _ = client.get(f"/evaluations/{run_id}")
        _ = client.get(f"/evaluations/{run_id}/summary")
        _ = client.get(f"/evaluations/{run_id}/questions")

        with self.SessionFactory() as db:
            rows = db.execute(select(EvaluationRun)).scalars().all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].run_name, "read_only_check")
            self.assertEqual(rows[0].status, "completed")

        # OpenAPI preserves existing routes and exposes all four Stage 6 GET endpoints.
        openapi = client.get("/openapi.json").json()
        paths = openapi["paths"]
        self.assertIn("/health", paths)
        self.assertIn("/chat", paths)
        self.assertIn("/documents", paths)
        self.assertIn("/conversations", paths)
        self.assertEqual(list(paths["/evaluations"].keys()), ["get"])
        self.assertEqual(list(paths["/evaluations/{run_id}"].keys()), ["get"])
        self.assertEqual(list(paths["/evaluations/{run_id}/summary"].keys()), ["get"])
        self.assertEqual(list(paths["/evaluations/{run_id}/questions"].keys()), ["get"])

        # Database failure maps cleanly to 503.
        app = create_app()

        class _FailingDB:
            def get_bind(self):
                return None

            def execute(self, *_args, **_kwargs):
                raise OperationalError("SELECT 1", {}, Exception("db unavailable"))

            def get(self, *_args, **_kwargs):
                raise OperationalError("SELECT 1", {}, Exception("db unavailable"))

        app.dependency_overrides[get_db] = lambda: _FailingDB()
        app.dependency_overrides[get_settings] = lambda: self.settings
        err_client = TestClient(app, headers=self.auth_headers)
        self.assertEqual(err_client.get("/evaluations").status_code, 503)
        self.assertEqual(err_client.get(f"/evaluations/{run_id}").status_code, 503)

    def test_all_evaluation_endpoints_require_authentication(self) -> None:
        t0 = datetime(2026, 12, 24, 8, 0, tzinfo=timezone.utc)
        run_id = self._seed_run(
            run_name="auth_check",
            status="completed",
            metrics=_make_phase7_metrics(),
            created_at=t0,
        )
        unauth_client = self._make_client(authenticated=False)
        for path in (
            "/evaluations",
            f"/evaluations/{run_id}",
            f"/evaluations/{run_id}/summary",
            f"/evaluations/{run_id}/questions",
        ):
            with self.subTest(path=path):
                self.assertEqual(unauth_client.get(path).status_code, 401)
                self.assertEqual(
                    unauth_client.get(path, headers={"Authorization": "Bearer invalid.jwt"}).status_code,
                    401,
                )

    def test_postgresql_jsonb_projection_and_summary_offline(self) -> None:
        """Verify PostgreSQL JSONB queries compile cleanly and match SQLite parity without live DB."""
        compiled_stmts: list[str] = []
        p7_id = uuid.uuid4()
        t0 = datetime(2026, 12, 25, 6, 24, tzinfo=timezone.utc)
        pg_dialect = postgresql.dialect()

        class _FakeDialect:
            name = "postgresql"

        class _FakeBind:
            dialect = _FakeDialect()

        class _FakeMappingsResult:
            def __init__(self, rows: list[dict]) -> None:
                self._rows = rows

            def all(self) -> list[dict]:
                return self._rows

            def first(self) -> dict | None:
                return self._rows[0] if self._rows else None

        class _FakeScalarResult:
            def __init__(self, val: int) -> None:
                self._val = val

            def scalar_one(self) -> int:
                return self._val

            def mappings(self) -> _FakeMappingsResult:
                raise AssertionError("scalar result does not expose mappings")

        class _FakeListResult:
            def __init__(self, rows: list[dict]) -> None:
                self._rows = rows

            def mappings(self) -> _FakeMappingsResult:
                return _FakeMappingsResult(self._rows)

        class _FakePostgresSession:
            def __init__(self, mode: str) -> None:
                self._mode = mode
                self._call = 0

            def get_bind(self):
                return _FakeBind()

            def execute(self, stmt):
                compiled_stmts.append(
                    str(stmt.compile(dialect=pg_dialect, compile_kwargs={"literal_binds": True}))
                )
                self._call += 1
                if self._mode == "list":
                    if self._call == 1:
                        return _FakeScalarResult(1)
                    return _FakeListResult(
                        [
                            {
                                "id": p7_id,
                                "run_name": "pg_p7_run",
                                "status": "completed",
                                "created_at": t0,
                                "phase": "phase7_agent_vs_baseline",
                                "schema_version": "1.0.0",
                                "evaluated_at": "2026-12-25T06:27:02+00:00",
                                "config": {"retrieval_method": "hybrid_rerank", "top_k": 10},
                                "counts": {"total_questions": 52, "answerable": 45, "unanswerable": 7},
                                "corpus": {"documents": 9, "chunks": 2008},
                                "has_methods": False,
                                "has_pipelines": True,
                                "has_paired": True,
                                "has_per_question": True,
                                "method_keys": None,
                                "pipeline_keys": ["no_agent", "agent"],
                            }
                        ]
                    )
                return _FakeListResult(
                    [
                        {
                            "id": p7_id,
                            "run_name": "pg_p7_run",
                            "status": "completed",
                            "created_at": t0,
                            "base_metrics": {
                                "schema_version": "1.0.0",
                                "phase": "phase7_agent_vs_baseline",
                                "config": {"top_k": 10},
                                "paired_comparison": {"common_ok_question_count": 52},
                                "unknown_top": "keep_me",
                            },
                            "stripped_methods": None,
                            "stripped_pipelines": {
                                "no_agent": {"pipeline": "no_agent", "completed_questions": 52},
                                "agent": {"pipeline": "agent", "completed_questions": 52},
                            },
                        }
                    ]
                )

        items, total = list_evaluation_runs(_FakePostgresSession("list"), status_filter="completed")
        self.assertEqual(total, 1)
        self.assertEqual(items[0]["run_format"], "phase7")
        self.assertEqual(items[0]["pipelines"], ["no_agent", "agent"])
        self.assertTrue(items[0]["has_paired_comparison"])
        self.assertTrue(items[0]["has_per_question"])
        self.assertIn("jsonb_object_keys", compiled_stmts[1])
        self.assertIn("jsonb_array_length", compiled_stmts[1])

        summary = get_evaluation_summary(_FakePostgresSession("summary"), run_id=p7_id)
        self.assertEqual(summary["run_format"], "phase7")
        self.assertEqual(summary["paired_comparison"]["common_ok_question_count"], 52)
        self.assertEqual(summary["extra_metrics"]["unknown_top"], "keep_me")
        self.assertNotIn("per_question", summary["pipelines"]["agent"])
        self.assertIn("jsonb_object_agg", compiled_stmts[2])
        self.assertIn("- 'per_question'", compiled_stmts[2])

    def test_live_postgresql_jsonb_endpoints_if_available(self) -> None:
        """Verify all four Stage 6 endpoints against live PostgreSQL evaluation_runs when reachable."""
        if not check_database_connection():
            self.skipTest(
                "Configured PostgreSQL instance is not reachable/authenticated from test runner."
            )

        app = create_app()

        def _override_live_db():
            db = SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_live_db
        app.dependency_overrides[get_settings] = lambda: self.settings
        with SessionLocal() as db:
            live_user = db.execute(select(User).where(User.is_active.is_(True))).scalars().first()
            if live_user is None:
                self.skipTest("PostgreSQL reachable, but no active user exists for live auth check.")
            live_token, _ = create_access_token(
                user_id=live_user.id,
                token_version=live_user.token_version,
                settings=self.settings,
            )
        client = TestClient(app, headers={"Authorization": f"Bearer {live_token}"})

        list_resp = client.get("/evaluations?limit=20&offset=0")
        self.assertEqual(list_resp.status_code, 200)
        list_body = list_resp.json()
        if list_body["total"] == 0:
            self.skipTest("PostgreSQL reachable, but evaluation_runs table has no seeded runs.")

        by_name = {item["run_name"]: item for item in list_body["items"]}
        if "phase6_baseline" in by_name:
            p6_id = by_name["phase6_baseline"]["id"]
            self.assertEqual(by_name["phase6_baseline"]["run_format"], "phase6")
            p6_sum = client.get(f"/evaluations/{p6_id}/summary")
            self.assertEqual(p6_sum.status_code, 200)
            self.assertIsNotNone(p6_sum.json()["methods"])
            for method_entry in p6_sum.json()["methods"].values():
                self.assertNotIn("per_question", method_entry)
            p6_q = client.get(f"/evaluations/{p6_id}/questions?limit=5&offset=0")
            self.assertEqual(p6_q.status_code, 200)
            self.assertTrue(p6_q.json()["available"])
            self.assertEqual(len(p6_q.json()["items"]), 5)

        if "phase7_agent_vs_baseline_retry1" in by_name:
            p7_id = by_name["phase7_agent_vs_baseline_retry1"]["id"]
            self.assertEqual(by_name["phase7_agent_vs_baseline_retry1"]["run_format"], "phase7")
            self.assertTrue(by_name["phase7_agent_vs_baseline_retry1"]["has_paired_comparison"])
            p7_sum = client.get(f"/evaluations/{p7_id}/summary")
            self.assertEqual(p7_sum.status_code, 200)
            self.assertIsNotNone(p7_sum.json()["pipelines"])
            self.assertIsNotNone(p7_sum.json()["paired_comparison"])
            for pipe_entry in p7_sum.json()["pipelines"].values():
                self.assertNotIn("per_question", pipe_entry)
            p7_q = client.get(f"/evaluations/{p7_id}/questions?limit=5&offset=0")
            self.assertEqual(p7_q.status_code, 200)
            self.assertTrue(p7_q.json()["available"])
            self.assertEqual(p7_q.json()["total"], 52)
            self.assertEqual(len(p7_q.json()["items"]), 5)

        # Ensure live runs count was not altered by read-only checks.
        after_resp = client.get("/evaluations?limit=20&offset=0")
        self.assertEqual(after_resp.json()["total"], list_body["total"])


if __name__ == "__main__":
    unittest.main()
