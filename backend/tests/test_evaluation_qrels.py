"""Offline unit tests for chunk-level qrels generation, overlap pruning, and validation."""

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
from app.db.models import Document, DocumentChunk  # noqa: E402
from app.db.session import create_db_engine  # noqa: E402
from app.evaluation.qrels import (  # noqa: E402
    QrelsError,
    format_qrels_review_table,
    generate_qrels,
    select_relevant_chunks_for_question,
    validate_qrels,
)


def _make_sqlite_factory() -> tuple[Any, sessionmaker[Session]]:
    eng = create_db_engine("sqlite:///:memory:")

    @event.listens_for(eng, "connect")
    def _fk_on(dbapi_conn, _record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(eng)
    return eng, sessionmaker(bind=eng, autoflush=False, autocommit=False, future=True)


class TestEvaluationQrels(unittest.TestCase):
    def test_overlap_tail_protection_prunes_redundant_overlap_chunk(self) -> None:
        evidence = (
            "BERT is designed to pre-train deep bidirectional representations "
            "from unlabeled text by jointly conditioning on both left and right context."
        )
        # Primary chunk contains 100% of evidence plus leading/trailing paper text.
        primary_chunk = (
            "Introduction to Masked Language Models. "
            + evidence
            + " As a result, pre-trained BERT models can be fine-tuned."
        )
        # Adjacent chunk repeats only the 75-char overlap tail (end of evidence) + new section.
        tail_overlap = (
            "by jointly conditioning on both left and right context. "
            "As a result, pre-trained BERT models can be fine-tuned with just one layer. "
            "Next section discusses GLUE benchmark setup in detail across eleven NLP tasks."
        )
        unrelated_chunk = "Table 2 lists hyperparameter sweeps for batch size and dropout."

        result = select_relevant_chunks_for_question(
            {
                "question_id": "q_006",
                "question_type": "conceptual",
                "doc_id": "bert",
                "page_number": 3,
                "supporting_evidence": evidence,
            },
            [
                {"chunk_id": "bert_p0003_c0007", "text": primary_chunk},
                {"chunk_id": "bert_p0003_c0008", "text": tail_overlap},
                {"chunk_id": "bert_p0003_c0009", "text": unrelated_chunk},
            ],
        )

        self.assertEqual(result["relevant_chunk_ids"], ["bert_p0003_c0007"])
        self.assertEqual(result["overlap_tail_excluded"], ["bert_p0003_c0008"])
        self.assertFalse(result["fallback_top_match_used"])

    def test_multi_chunk_spanning_evidence_keeps_both_chunks(self) -> None:
        first_half = (
            "Scaled dot-product attention computes compatibility weights between queries "
            "and keys using softmax normalization over the key dimension."
        )
        second_half = (
            "Multi-head attention projects queries, keys, and values across multiple "
            "subspaces so the model attends jointly to different positions."
        )
        result = select_relevant_chunks_for_question(
            {
                "question_id": "q_002",
                "question_type": "technical",
                "doc_id": "attention",
                "page_number": 4,
                "supporting_evidence": first_half + " " + second_half,
            },
            [
                {"chunk_id": "att_p0004_c0001", "text": first_half},
                {"chunk_id": "att_p0004_c0002", "text": second_half},
            ],
        )

        self.assertEqual(
            result["relevant_chunk_ids"],
            ["att_p0004_c0001", "att_p0004_c0002"],
        )
        self.assertEqual(result["overlap_tail_excluded"], [])

    def test_generate_and_validate_qrels_against_sqlite_db(self) -> None:
        engine, factory = _make_sqlite_factory()
        try:
            with factory() as session:
                doc = Document(
                    doc_id="dpr",
                    title="Dense Passage Retrieval",
                    filename="dpr.pdf",
                    file_path="backend/data/papers/dpr.pdf",
                    page_count=13,
                    status="completed",
                )
                session.add(doc)
                session.flush()
                session.add_all(
                    [
                        DocumentChunk(
                            chunk_id="dpr_p0003_c0001",
                            document_id=doc.id,
                            doc_id="dpr",
                            page=3,
                            text=(
                                "DPR uses two independent BERT encoders for questions and passages "
                                "and scores similarity using the inner product."
                            ),
                        ),
                        DocumentChunk(
                            chunk_id="dpr_p0003_c0002",
                            document_id=doc.id,
                            doc_id="dpr",
                            page=3,
                            text="Evaluation datasets include Natural Questions and TriviaQA.",
                        ),
                    ]
                )
                session.commit()

                benchmark_payload = {
                    "version": "1.0.0",
                    "questions": [
                        {
                            "question_id": "q_001",
                            "question": "How does DPR encode questions and passages?",
                            "is_answerable": True,
                            "question_type": "technical",
                            "doc_id": "dpr",
                            "page_number": 3,
                            "supporting_evidence": (
                                "DPR uses two independent BERT encoders for questions and passages "
                                "and scores similarity using the inner product."
                            ),
                        },
                        {
                            "question_id": "q_046",
                            "question": "What architecture does GPT-4 use?",
                            "is_answerable": False,
                            "question_type": "unanswerable",
                            "unanswerable_reason": "Out of scope.",
                        },
                    ],
                }

                with tempfile.TemporaryDirectory() as tmpdir:
                    bpath = Path(tmpdir) / "benchmark.json"
                    bpath.write_text(json.dumps(benchmark_payload), encoding="utf-8")

                    qrels_data = generate_qrels(session, benchmark_path=bpath)
                    self.assertFalse(qrels_data["reviewed"])
                    self.assertEqual(
                        qrels_data["validation_status"],
                        "db_verified_pending_manual_review",
                    )
                    self.assertEqual(qrels_data["summary"]["answerable_questions"], 1)
                    self.assertEqual(qrels_data["summary"]["unanswerable_questions_excluded"], 1)
                    self.assertEqual(
                        qrels_data["qrels"][0]["relevant_chunk_ids"],
                        ["dpr_p0003_c0001"],
                    )

                    validated = validate_qrels(qrels_data, db_session=session, benchmark_path=bpath)
                    self.assertEqual(validated, {"q_001": ["dpr_p0003_c0001"]})

                    table = format_qrels_review_table(qrels_data)
                    self.assertIn("q_001", table)
                    self.assertIn("dpr_p0003_c0001", table)

                    # Mutate to non-existent chunk ID -> validate_qrels must fail loudly.
                    qrels_data["qrels"][0]["relevant_chunk_ids"] = ["missing_chunk"]
                    with self.assertRaises(QrelsError):
                        validate_qrels(qrels_data, db_session=session)
        finally:
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
