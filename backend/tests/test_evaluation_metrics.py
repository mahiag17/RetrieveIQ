"""Offline unit tests for Phase 6 retrieval evaluation metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.evaluation.metrics import (  # noqa: E402
    compute_threshold_diagnostics,
    deduplicate_chunk_ids,
    evaluate_query_predictions,
    hit_at_k,
    mean_hit_at_k,
    mean_recall_at_k,
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
    summarize_latencies,
    summarize_scores,
)


class TestEvaluationMetrics(unittest.TestCase):
    def test_hand_calculated_example_1_single_and_multi_relevant(self) -> None:
        # Inspection report Example 1:
        # q1 relevant={c1, c2}; retrieved=[c9, c1, c8, c7, c6, c2, c3, c4, c5, c0]
        #   Recall@5 = 1/2 = 0.5, Recall@10 = 2/2 = 1.0, RR = 1/2 = 0.5
        # q2 relevant={c10}; retrieved=[c10, c11, c12, c13, c14, c15, c16, c17, c18, c19]
        #   Recall@5 = 1.0, Recall@10 = 1.0, RR = 1.0
        # Aggregates: Recall@5 = 0.75, Recall@10 = 1.0, MRR = 0.75
        q1_ret = ["c9", "c1", "c8", "c7", "c6", "c2", "c3", "c4", "c5", "c0"]
        q1_rel = {"c1", "c2"}
        q2_ret = ["c10", "c11", "c12", "c13", "c14", "c15", "c16", "c17", "c18", "c19"]
        q2_rel = {"c10"}

        self.assertAlmostEqual(recall_at_k(q1_ret, q1_rel, 5), 0.5)
        self.assertAlmostEqual(recall_at_k(q1_ret, q1_rel, 10), 1.0)
        self.assertAlmostEqual(reciprocal_rank(q1_ret, q1_rel, cutoff=10), 0.5)

        dataset = [(q1_ret, q1_rel), (q2_ret, q2_rel)]
        self.assertAlmostEqual(mean_recall_at_k(dataset, 5), 0.75)
        self.assertAlmostEqual(mean_recall_at_k(dataset, 10), 1.0)
        self.assertAlmostEqual(mean_hit_at_k(dataset, 5), 1.0)
        self.assertAlmostEqual(mean_reciprocal_rank(dataset, cutoff=10), 0.75)

    def test_hand_calculated_example_2_miss_partial_hit_and_rank_1(self) -> None:
        # Inspection report Example 2:
        # q1 relevant={a1, a2, a3}; retrieved has a2 at rank 3, a3 at rank 8 -> R@5=1/3, R@10=2/3, RR=1/3
        # q2 relevant={b1}; no relevant hit -> R@5=0, R@10=0, RR=0
        # q3 relevant={d1}; d1 at rank 1 -> R@5=1, R@10=1, RR=1
        # Aggregates: Recall@5 = 4/9, Recall@10 = 5/9, MRR = 4/9
        q1_ret = ["x1", "x2", "a2", "x4", "x5", "x6", "x7", "a3", "x9", "x10"]
        q2_ret = [f"y{i}" for i in range(1, 11)]
        q3_ret = ["d1"] + [f"z{i}" for i in range(2, 11)]

        dataset = [
            (q1_ret, {"a1", "a2", "a3"}),
            (q2_ret, {"b1"}),
            (q3_ret, {"d1"}),
        ]
        self.assertAlmostEqual(mean_recall_at_k(dataset, 5), 4.0 / 9.0, places=10)
        self.assertAlmostEqual(mean_recall_at_k(dataset, 10), 5.0 / 9.0, places=10)
        self.assertAlmostEqual(mean_hit_at_k(dataset, 5), 2.0 / 3.0, places=10)
        self.assertAlmostEqual(mean_hit_at_k(dataset, 10), 2.0 / 3.0, places=10)
        self.assertAlmostEqual(mean_reciprocal_rank(dataset, cutoff=10), 4.0 / 9.0, places=10)

    def test_duplicate_retrieved_chunk_ids_do_not_inflate_recall(self) -> None:
        # Duplicate 'c1' in retrieved list must count only once toward recall and preserve rank.
        retrieved = ["c1", "c1", "c2", "c9", "c8"]
        relevant = {"c1", "c2"}
        self.assertEqual(deduplicate_chunk_ids(retrieved), ["c1", "c2", "c9", "c8"])
        self.assertAlmostEqual(recall_at_k(["c1", "c1"], relevant, 5), 0.5)
        self.assertAlmostEqual(hit_at_k(["c9", "c2"], relevant, 1), 0.0)
        self.assertAlmostEqual(hit_at_k(["c9", "c2"], relevant, 2), 1.0)
        self.assertAlmostEqual(reciprocal_rank(["x", "c2", "c1"], relevant, cutoff=1), 0.0)

    def test_empty_relevant_set_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            recall_at_k(["c1"], set(), 5)
        with self.assertRaises(ValueError):
            hit_at_k(["c1"], [], 5)
        with self.assertRaises(ValueError):
            reciprocal_rank(["c1"], set())

    def test_invalid_cutoffs_and_empty_inputs_raise_value_error(self) -> None:
        for bad_k in (0, -1, True, "5"):
            with self.assertRaises(ValueError):
                recall_at_k(["c1"], {"c1"}, bad_k)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                hit_at_k(["c1"], {"c1"}, bad_k)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                reciprocal_rank(["c1"], {"c1"}, cutoff=bad_k)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            mean_recall_at_k([], 5)
        with self.assertRaises(ValueError):
            mean_hit_at_k([], 5)
        with self.assertRaises(ValueError):
            mean_reciprocal_rank([])

    def test_evaluate_query_predictions_groups_by_question_type(self) -> None:
        records = [
            {
                "question_id": "q1",
                "question_type": "factual",
                "retrieved_chunk_ids": ["c1", "c2", "c3"],
                "relevant_chunk_ids": ["c1"],
            },
            {
                "question_id": "q2",
                "question_type": "conceptual",
                "retrieved_chunk_ids": ["x1", "c4", "c5"],
                "relevant_chunk_ids": ["c4", "c5"],
            },
        ]
        summary = evaluate_query_predictions(records, k_values=(1, 5, 10), mrr_cutoff=10)
        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["recall_at_1"], 0.5)
        self.assertAlmostEqual(summary["recall_at_5"], 1.0)
        self.assertAlmostEqual(summary["mrr_at_10"], 0.75)
        self.assertAlmostEqual(summary["by_question_type"]["factual"]["mrr_at_10"], 1.0)
        self.assertAlmostEqual(summary["by_question_type"]["conceptual"]["recall_at_1"], 0.0)
        self.assertAlmostEqual(summary["by_question_type"]["conceptual"]["mrr_at_10"], 0.5)

    def test_latency_and_score_summaries_and_threshold_diagnostics(self) -> None:
        lat = summarize_latencies([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertEqual(lat["count"], 5)
        self.assertAlmostEqual(lat["min_ms"], 10.0)
        self.assertAlmostEqual(lat["mean_ms"], 30.0)
        self.assertAlmostEqual(lat["p50_ms"], 30.0)
        self.assertAlmostEqual(lat["p95_ms"], 48.0)
        self.assertAlmostEqual(lat["max_ms"], 50.0)

        with self.assertRaises(ValueError):
            summarize_latencies([])
        with self.assertRaises(ValueError):
            summarize_latencies([-1.0])
        with self.assertRaises(ValueError):
            summarize_latencies([float("nan")])

        empty_scores = summarize_scores([])
        self.assertEqual(empty_scores["count"], 0)
        self.assertIsNone(empty_scores["mean"])

        scores = summarize_scores([-1.5, 0.5, 2.5, 4.5])
        self.assertEqual(scores["count"], 4)
        self.assertAlmostEqual(scores["min"], -1.5)
        self.assertAlmostEqual(scores["mean"], 1.5)
        self.assertAlmostEqual(scores["max"], 4.5)

        diag = compute_threshold_diagnostics(
            answerable_top1_scores=[2.0, 4.0, -0.5],
            unanswerable_top1_scores=[-2.0, -1.0, 0.5],
            thresholds=[0.0],
        )
        self.assertEqual(diag[0]["unanswerable_rejected"], 2)
        self.assertAlmostEqual(diag[0]["unanswerable_rejection_rate"], 2.0 / 3.0)
        self.assertEqual(diag[0]["answerable_retained"], 2)
        self.assertAlmostEqual(diag[0]["answerable_retention_rate"], 2.0 / 3.0)


if __name__ == "__main__":
    unittest.main()
