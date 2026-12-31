"""Unit tests for HybridRetriever and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import sys
import unittest
import uuid
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.retrieval.bm25_index import BM25RetrievalError  # noqa: E402
from app.retrieval.dense import DenseRetrievalError, RetrievedPassage  # noqa: E402
from app.retrieval.hybrid import (  # noqa: E402
    DEFAULT_CANDIDATE_K,
    DEFAULT_RRF_K,
    HybridRetrievalError,
    HybridRetriever,
    reciprocal_rank_fusion,
)


def _passage(
    chunk_id: str,
    *,
    doc_id: str = "attention_is_all_you_need",
    title: str = "Attention Is All You Need",
    page: int = 3,
    text: str | None = None,
    score: float = 1.0,
) -> RetrievedPassage:
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "document_title": title,
        "page": page,
        "text": text or f"Evidence passage for {chunk_id}.",
        "score": score,
    }


class _StubRetriever:
    """In-memory retriever stub recording call arguments."""

    def __init__(
        self,
        results: list[RetrievedPassage] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.results = results or []
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        question: str,
        db_session: Any = None,
        *,
        user_id: Any = None,
        top_k: int | None = None,
        doc_id: str | None = None,
    ) -> list[RetrievedPassage]:
        self.calls.append(
            {
                "question": question,
                "db_session": db_session,
                "user_id": user_id,
                "top_k": top_k,
                "doc_id": doc_id,
            }
        )
        if self.error is not None:
            raise self.error
        filtered = [
            item
            for item in self.results
            if doc_id is None or item["doc_id"] == doc_id
        ]
        return filtered[:top_k] if top_k is not None else filtered


class TestHybridRetrieval(unittest.TestCase):
    def setUp(self) -> None:
        self.user_id = uuid.uuid4()

    def test_rrf_score_calculation_and_ordering(self) -> None:
        # c_shared appears at rank 2 in both lists: 1/(60+2) + 1/(60+2) = 2/62 = 0.032258...
        # c_bm25_top appears only at rank 1 in BM25: 1/(60+1) = 0.016393...
        # c_dense_top appears only at rank 1 in Dense: 1/(60+1) = 0.016393...
        bm25 = _StubRetriever(
            [_passage("c_bm25_top", score=19.5), _passage("c_shared", score=14.0)]
        )
        dense = _StubRetriever(
            [_passage("c_dense_top", score=0.91), _passage("c_shared", score=0.84)]
        )
        hybrid = HybridRetriever(bm25_retriever=bm25, dense_retriever=dense)

        results = hybrid.retrieve("scaled dot-product attention", db_session=object(), user_id=self.user_id)
        self.assertEqual([r["chunk_id"] for r in results], ["c_shared", "c_bm25_top", "c_dense_top"])
        self.assertAlmostEqual(results[0]["score"], 1.0 / 62.0 + 1.0 / 62.0, places=10)
        self.assertAlmostEqual(results[1]["score"], 1.0 / 61.0, places=10)
        self.assertAlmostEqual(results[2]["score"], 1.0 / 61.0, places=10)

    def test_custom_rrf_k_updates_scores(self) -> None:
        bm25 = _StubRetriever([_passage("c1"), _passage("c2")])
        dense = _StubRetriever([_passage("c2"), _passage("c3")])
        hybrid = HybridRetriever(bm25_retriever=bm25, dense_retriever=dense, rrf_k=10)

        results = hybrid.retrieve("attention", db_session=object(), user_id=self.user_id, rrf_k=20)
        by_id = {r["chunk_id"]: r for r in results}
        self.assertAlmostEqual(by_id["c2"]["score"], 1.0 / 22.0 + 1.0 / 21.0, places=10)
        self.assertAlmostEqual(by_id["c1"]["score"], 1.0 / 21.0, places=10)
        self.assertAlmostEqual(by_id["c3"]["score"], 1.0 / 22.0, places=10)

    def test_duplicate_chunk_merging_across_and_within_lists(self) -> None:
        bm25_list = [_passage("c_dup"), _passage("c_dup"), _passage("c_only_bm25")]
        dense_list = [_passage("c_only_dense"), _passage("c_dup")]

        fused = reciprocal_rank_fusion([bm25_list, dense_list], rrf_k=DEFAULT_RRF_K)
        chunk_ids = [item["chunk_id"] for item in fused]
        self.assertEqual(len(chunk_ids), 3)
        self.assertEqual(set(chunk_ids), {"c_dup", "c_only_bm25", "c_only_dense"})

        # c_dup counts once from BM25 rank 1 and once from Dense rank 2.
        by_id = {item["chunk_id"]: item for item in fused}
        self.assertAlmostEqual(by_id["c_dup"]["score"], 1.0 / 61.0 + 1.0 / 62.0, places=10)

    def test_bm25_only_and_dense_only_chunks_preserved(self) -> None:
        bm25 = _StubRetriever([_passage("bm25_unique", doc_id="dpr", page=4)])
        dense = _StubRetriever([_passage("dense_unique", doc_id="lora", page=2)])
        hybrid = HybridRetriever(bm25_retriever=bm25, dense_retriever=dense)

        results = hybrid.retrieve("query", db_session=object(), user_id=self.user_id, top_k=5)
        self.assertEqual({r["chunk_id"] for r in results}, {"bm25_unique", "dense_unique"})

    def test_empty_results_from_one_or_both_retrievers(self) -> None:
        dense_only = HybridRetriever(
            bm25_retriever=_StubRetriever([]),
            dense_retriever=_StubRetriever([_passage("d1")]),
        )
        res_dense = dense_only.retrieve("query", db_session=object(), user_id=self.user_id)
        self.assertEqual([r["chunk_id"] for r in res_dense], ["d1"])

        bm25_only = HybridRetriever(
            bm25_retriever=_StubRetriever([_passage("b1")]),
            dense_retriever=_StubRetriever([]),
        )
        res_bm25 = bm25_only.retrieve("query", db_session=object(), user_id=self.user_id)
        self.assertEqual([r["chunk_id"] for r in res_bm25], ["b1"])

        both_empty = HybridRetriever(
            bm25_retriever=_StubRetriever([]),
            dense_retriever=_StubRetriever([]),
        )
        self.assertEqual(both_empty.retrieve("query", db_session=object(), user_id=self.user_id), [])

    def test_top_k_and_candidate_k_behavior(self) -> None:
        bm25 = _StubRetriever([_passage(f"b{i}") for i in range(1, 10)])
        dense = _StubRetriever([_passage(f"d{i}") for i in range(1, 10)])
        hybrid = HybridRetriever(
            bm25_retriever=bm25,
            dense_retriever=dense,
            default_top_k=4,
            candidate_k=15,
        )

        dummy_session = object()
        results = hybrid.retrieve("multi-head attention", db_session=dummy_session, user_id=self.user_id, top_k=3)
        self.assertEqual(len(results), 3)
        self.assertEqual(bm25.calls[0]["top_k"], 15)
        self.assertEqual(dense.calls[0]["top_k"], 15)

        results_override = hybrid.retrieve(
            "multi-head attention",
            db_session=dummy_session,
            user_id=self.user_id,
            candidate_k=25,
        )
        self.assertEqual(len(results_override), 4)
        self.assertEqual(bm25.calls[1]["top_k"], 25)
        self.assertEqual(dense.calls[1]["top_k"], 25)

    def test_default_candidate_k_is_20_and_doc_id_filter_is_forwarded(self) -> None:
        bm25 = _StubRetriever(
            [
                _passage("dpr_c1", doc_id="dpr", title="Dense Passage Retrieval", page=3),
                _passage("bert_c1", doc_id="bert", title="BERT", page=2),
            ]
        )
        dense = _StubRetriever(
            [
                _passage("dpr_c1", doc_id="dpr", title="Dense Passage Retrieval", page=3),
                _passage("rag_c1", doc_id="rag", title="RAG", page=5),
            ]
        )
        hybrid = HybridRetriever(bm25_retriever=bm25, dense_retriever=dense)
        self.assertEqual(hybrid.candidate_k, DEFAULT_CANDIDATE_K)
        self.assertEqual(hybrid.rrf_k, DEFAULT_RRF_K)

        results = hybrid.retrieve("encoders", db_session=object(), user_id=self.user_id, doc_id=" dpr ")
        self.assertEqual([r["chunk_id"] for r in results], ["dpr_c1"])
        self.assertEqual(bm25.calls[0]["doc_id"], "dpr")
        self.assertEqual(dense.calls[0]["doc_id"], "dpr")
        self.assertEqual(bm25.calls[0]["top_k"], 20)
        self.assertEqual(dense.calls[0]["top_k"], 20)

    def test_metadata_preservation(self) -> None:
        expected_text = "LoRA freezes pretrained weights and injects trainable rank matrices."
        bm25 = _StubRetriever(
            [
                _passage(
                    "lora_p0004_c0001_abc",
                    doc_id="lora",
                    title="LoRA: Low-Rank Adaptation of Large Language Models",
                    page=4,
                    text=expected_text,
                    score=24.5,
                )
            ]
        )
        dense = _StubRetriever(
            [
                _passage(
                    "lora_p0004_c0001_abc",
                    doc_id="lora",
                    title="LoRA: Low-Rank Adaptation of Large Language Models",
                    page=4,
                    text=expected_text,
                    score=0.92,
                )
            ]
        )
        hybrid = HybridRetriever(bm25_retriever=bm25, dense_retriever=dense)
        results = hybrid.retrieve("Low-Rank Adaptation", db_session=object(), user_id=self.user_id)

        self.assertEqual(len(results), 1)
        hit = results[0]
        self.assertEqual(hit["chunk_id"], "lora_p0004_c0001_abc")
        self.assertEqual(hit["doc_id"], "lora")
        self.assertEqual(
            hit["document_title"],
            "LoRA: Low-Rank Adaptation of Large Language Models",
        )
        self.assertEqual(hit["page"], 4)
        self.assertEqual(hit["text"], expected_text)
        self.assertAlmostEqual(hit["score"], 2.0 / 61.0, places=10)

    def test_invalid_parameters_raise_value_error(self) -> None:
        bm25 = _StubRetriever([])
        dense = _StubRetriever([])

        for bad in (0, -5, True, "5", 1.5):
            with self.assertRaises(ValueError):
                HybridRetriever(bm25, dense, default_top_k=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                HybridRetriever(bm25, dense, candidate_k=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                HybridRetriever(bm25, dense, rrf_k=bad)  # type: ignore[arg-type]

        hybrid = HybridRetriever(bm25, dense)
        for bad_query in ("", "   ", None):
            with self.assertRaises(ValueError):
                hybrid.retrieve(bad_query, db_session=object(), user_id=self.user_id)  # type: ignore[arg-type]

        for bad in (0, -1, False, "3"):
            with self.assertRaises(ValueError):
                hybrid.retrieve("valid", db_session=object(), user_id=self.user_id, top_k=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                hybrid.retrieve("valid", db_session=object(), user_id=self.user_id, candidate_k=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                hybrid.retrieve("valid", db_session=object(), user_id=self.user_id, rrf_k=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                reciprocal_rank_fusion([], rrf_k=bad)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            hybrid.retrieve("valid", db_session=object(), user_id=self.user_id, doc_id="   ")

    def test_retriever_failures_raise_hybrid_retrieval_error(self) -> None:
        bm25_failing = HybridRetriever(
            bm25_retriever=_StubRetriever(error=BM25RetrievalError("pg connection failed")),
            dense_retriever=_StubRetriever([_passage("d1")]),
        )
        with self.assertRaises(HybridRetrievalError):
            bm25_failing.retrieve("attention", db_session=object(), user_id=self.user_id)

        dense_failing = HybridRetriever(
            bm25_retriever=_StubRetriever([_passage("b1")]),
            dense_retriever=_StubRetriever(error=DenseRetrievalError("qdrant unavailable")),
        )
        with self.assertRaises(HybridRetrievalError):
            dense_failing.retrieve("attention", db_session=object(), user_id=self.user_id)


if __name__ == "__main__":
    unittest.main()
