"""Offline unit tests for RetrievalDispatcher (no downloads or live services)."""

from __future__ import annotations

import copy
import sys
import unittest
import uuid
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.retrieval.bm25_index import BM25RetrievalError, BM25Retriever  # noqa: E402
from app.retrieval.dense import DenseRetrievalError, DenseRetriever, RetrievedPassage  # noqa: E402
from app.retrieval.dispatcher import (  # noqa: E402
    RetrievalDispatcher,
    RetrievalDispatcherError,
    RetrievalMethod,
    UnknownRetrievalMethodError,
)
from app.retrieval.hybrid import HybridRetrievalError, HybridRetriever  # noqa: E402
from app.retrieval.reranker import CrossEncoderReranker, RerankingError  # noqa: E402


def _passage(
    chunk_id: str,
    *,
    doc_id: str = "dpr",
    document_title: str = "Dense Passage Retrieval for Open-Domain Question Answering",
    page: int = 3,
    text: str | None = None,
    score: float = 1.0,
) -> RetrievedPassage:
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "document_title": document_title,
        "page": page,
        "text": text or f"Passage text for {chunk_id}.",
        "score": score,
    }


class _StubRetriever:
    """Stub for BM25Retriever, DenseRetriever, or HybridRetriever."""

    def __init__(
        self,
        results: list[RetrievedPassage] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.results = results if results is not None else []
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        question: str,
        db_session: Any = None,
        *,
        user_id: Any = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        doc_id: str | None = None,
    ) -> list[RetrievedPassage]:
        self.calls.append(
            {
                "question": question,
                "db_session": db_session,
                "user_id": user_id,
                "top_k": top_k,
                "candidate_k": candidate_k,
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


class _FakeCrossEncoderModel:
    """In-memory cross-encoder model for testing real CrossEncoderReranker lazily."""

    def __init__(self, scores_by_text: dict[str, float] | None = None) -> None:
        self.scores_by_text = scores_by_text or {}
        self.calls: list[list[tuple[str, str]]] = []

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 16,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> list[float]:
        self.calls.append(list(pairs))
        return [float(self.scores_by_text.get(text, 0.0)) for _, text in pairs]


class _SpyReranker:
    """Simple spy reranker for checking call arguments and exception wrapping."""

    def __init__(
        self,
        *,
        error: Exception | None = None,
    ) -> None:
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def rerank(
        self,
        question: str,
        passages: list[RetrievedPassage],
        *,
        top_k: int | None = None,
    ) -> list[RetrievedPassage]:
        self.calls.append(
            {
                "question": question,
                "passages": passages,
                "top_k": top_k,
            }
        )
        if self.error is not None:
            raise self.error
        copied = copy.deepcopy(passages)
        reversed_items = list(reversed(copied))
        for idx, item in enumerate(reversed_items):
            item["score"] = float(len(reversed_items) - idx)
        return reversed_items[:top_k] if top_k is not None else reversed_items


class TestRetrievalDispatcher(unittest.TestCase):
    def setUp(self) -> None:
        self.user_id = uuid.uuid4()

    def test_bm25_dense_hybrid_and_hybrid_rerank_dispatch(self) -> None:
        bm25_hit = _passage("b1", score=18.5, page=2)
        dense_hit = _passage("d1", score=0.87, page=4)
        hybrid_c1 = _passage("h1", score=0.032, page=1, text="First hybrid candidate")
        hybrid_c2 = _passage("h2", score=0.029, page=9, text="Second hybrid candidate")

        bm25 = _StubRetriever([bm25_hit])
        dense = _StubRetriever([dense_hit])
        hybrid = _StubRetriever([hybrid_c1, hybrid_c2])
        fake_ce_model = _FakeCrossEncoderModel(
            {"First hybrid candidate": 1.2, "Second hybrid candidate": 7.5}
        )
        reranker = CrossEncoderReranker(model_loader=lambda *_, **__: fake_ce_model)

        dispatcher = RetrievalDispatcher(
            bm25_retriever=bm25,
            dense_retriever=dense,
            hybrid_retriever=hybrid,
            reranker=reranker,
        )
        db = object()

        # 1. BM25
        bm25_res = dispatcher.retrieve(
            "bm25", "  How does DPR retrieve passages?  ", db, user_id=self.user_id, top_k=3, doc_id=" dpr "
        )
        self.assertEqual(bm25_res, [bm25_hit])
        self.assertEqual(
            bm25.calls[0],
            {
                "question": "How does DPR retrieve passages?",
                "db_session": db,
                "user_id": self.user_id,
                "top_k": 3,
                "candidate_k": None,
                "doc_id": "dpr",
            },
        )
        self.assertFalse(reranker.is_loaded)

        # 2. Dense (using Enum)
        dense_res = dispatcher.retrieve(
            RetrievalMethod.DENSE, "How does DPR retrieve passages?", db, user_id=self.user_id, top_k=4, doc_id="dpr"
        )
        self.assertEqual(dense_res, [dense_hit])
        self.assertEqual(
            dense.calls[0],
            {
                "question": "How does DPR retrieve passages?",
                "db_session": db,
                "user_id": self.user_id,
                "top_k": 4,
                "candidate_k": None,
                "doc_id": "dpr",
            },
        )
        self.assertFalse(reranker.is_loaded)

        # 3. Hybrid
        hybrid_res = dispatcher.retrieve(
            "HYBRID", "How does DPR retrieve passages?", db, user_id=self.user_id, top_k=1, candidate_k=15, doc_id="dpr"
        )
        self.assertEqual(hybrid_res, [hybrid_c1])
        self.assertEqual(
            hybrid.calls[0],
            {
                "question": "How does DPR retrieve passages?",
                "db_session": db,
                "user_id": self.user_id,
                "top_k": 1,
                "candidate_k": 15,
                "doc_id": "dpr",
            },
        )
        self.assertFalse(reranker.is_loaded)

        # 4. Hybrid + Rerank (lazy loads cross-encoder only now)
        reranked_res = dispatcher.retrieve(
            "hybrid_rerank",
            "How does DPR retrieve passages?",
            db,
            user_id=self.user_id,
            top_k=1,
            candidate_k=20,
            doc_id="dpr",
        )
        self.assertTrue(reranker.is_loaded)
        self.assertEqual(len(reranked_res), 1)
        self.assertEqual(reranked_res[0]["chunk_id"], "h2")
        self.assertEqual(reranked_res[0]["doc_id"], "dpr")
        self.assertEqual(
            reranked_res[0]["document_title"],
            "Dense Passage Retrieval for Open-Domain Question Answering",
        )
        self.assertEqual(reranked_res[0]["page"], 9)
        self.assertEqual(reranked_res[0]["text"], "Second hybrid candidate")
        self.assertAlmostEqual(reranked_res[0]["score"], 7.5)

    def test_hybrid_rerank_fetches_candidate_k_before_top_k_truncation(self) -> None:
        candidates = [_passage(f"c{i}", page=i) for i in range(1, 21)]
        original_snapshot = copy.deepcopy(candidates)

        hybrid = _StubRetriever(candidates)
        spy_reranker = _SpyReranker()
        dispatcher = RetrievalDispatcher(
            bm25_retriever=_StubRetriever([]),
            dense_retriever=_StubRetriever([]),
            hybrid_retriever=hybrid,
            reranker=spy_reranker,
        )

        results = dispatcher.retrieve(
            method="hybrid_rerank",
            question="DPR architecture",
            db_session=object(),
            user_id=self.user_id,
            top_k=5,
            candidate_k=20,
        )

        # Hybrid stage must be asked for all 20 candidates, not truncated to top_k=5.
        self.assertEqual(hybrid.calls[0]["top_k"], 20)
        self.assertEqual(hybrid.calls[0]["candidate_k"], 20)
        self.assertEqual(len(spy_reranker.calls[0]["passages"]), 20)
        self.assertEqual(spy_reranker.calls[0]["top_k"], 5)
        self.assertEqual([r["chunk_id"] for r in results], ["c20", "c19", "c18", "c17", "c16"])
        # Original candidate objects passed through hybrid remain unmutated.
        self.assertEqual(candidates, original_snapshot)

        # Even if caller asks for candidate_k < top_k, expand pool to at least top_k.
        dispatcher.retrieve(
            method="hybrid_rerank",
            question="DPR architecture",
            db_session=object(),
            user_id=self.user_id,
            top_k=12,
            candidate_k=5,
        )
        self.assertEqual(hybrid.calls[1]["top_k"], 12)
        self.assertEqual(hybrid.calls[1]["candidate_k"], 12)

    def test_default_component_construction_and_instance_reuse(self) -> None:
        # Constructing RetrievalDispatcher with no arguments must NOT download/load models.
        dispatcher = RetrievalDispatcher()
        self.assertIsInstance(dispatcher.bm25_retriever, BM25Retriever)
        self.assertIsInstance(dispatcher.dense_retriever, DenseRetriever)
        self.assertIsInstance(dispatcher.hybrid_retriever, HybridRetriever)
        self.assertIsInstance(dispatcher.reranker, CrossEncoderReranker)
        self.assertFalse(dispatcher.dense_retriever.embedder.is_loaded)
        self.assertFalse(dispatcher.reranker.is_loaded)

        # Injecting bm25 + dense without hybrid reuses those same instances inside HybridRetriever.
        bm25_stub = _StubRetriever([_passage("c_shared", score=12.0)])
        dense_stub = _StubRetriever([_passage("c_shared", score=0.9)])
        injected = RetrievalDispatcher(bm25_retriever=bm25_stub, dense_retriever=dense_stub)
        self.assertIs(injected.hybrid_retriever.bm25_retriever, bm25_stub)
        self.assertIs(injected.hybrid_retriever.dense_retriever, dense_stub)

        db = object()
        injected.retrieve("hybrid", "q1", db, user_id=self.user_id, top_k=2)
        injected.retrieve("hybrid", "q2", db, user_id=self.user_id, top_k=2)
        self.assertEqual(len(bm25_stub.calls), 2)
        self.assertEqual(len(dense_stub.calls), 2)

    def test_empty_results_across_methods_and_unloaded_reranker(self) -> None:
        empty_bm25 = _StubRetriever([])
        empty_dense = _StubRetriever([])
        empty_hybrid = _StubRetriever([])
        load_calls = 0

        def tracking_loader(*_args: Any, **_kwargs: Any) -> _FakeCrossEncoderModel:
            nonlocal load_calls
            load_calls += 1
            return _FakeCrossEncoderModel()

        reranker = CrossEncoderReranker(model_loader=tracking_loader)
        dispatcher = RetrievalDispatcher(
            bm25_retriever=empty_bm25,
            dense_retriever=empty_dense,
            hybrid_retriever=empty_hybrid,
            reranker=reranker,
        )
        db = object()

        for method in ("bm25", "dense", "hybrid", "hybrid_rerank"):
            self.assertEqual(dispatcher.retrieve(method, "unknown concept", db, user_id=self.user_id), [])

        self.assertEqual(load_calls, 0)
        self.assertFalse(reranker.is_loaded)

    def test_hybrid_rerank_with_real_reranker_preserves_original_hybrid_candidates(self) -> None:
        hybrid_candidates = [
            _passage("c1", page=1, text="First RRF chunk.", score=0.032522),
            _passage("c2", page=4, text="Highly relevant DPR encoder chunk.", score=0.016129),
            _passage("c3", page=7, text="Third RRF chunk.", score=0.028986),
        ]
        original_snapshot = copy.deepcopy(hybrid_candidates)
        original_scores = [item["score"] for item in hybrid_candidates]

        fake_model = _FakeCrossEncoderModel(
            {
                "First RRF chunk.": 1.25,
                "Highly relevant DPR encoder chunk.": 8.75,
                "Third RRF chunk.": -0.5,
            }
        )
        reranker = CrossEncoderReranker(model_loader=lambda *_, **__: fake_model)
        hybrid = _StubRetriever(hybrid_candidates)
        dispatcher = RetrievalDispatcher(
            bm25_retriever=_StubRetriever([]),
            dense_retriever=_StubRetriever([]),
            hybrid_retriever=hybrid,
            reranker=reranker,
        )

        reranked = dispatcher.retrieve(
            method="hybrid_rerank",
            question="How do DPR encoders work?",
            db_session=object(),
            user_id=self.user_id,
            top_k=2,
            candidate_k=10,
        )

        self.assertEqual([item["chunk_id"] for item in reranked], ["c2", "c1"])
        self.assertAlmostEqual(reranked[0]["score"], 8.75)
        self.assertAlmostEqual(reranked[1]["score"], 1.25)

        # Confirm original hybrid candidate dicts and RRF scores were not mutated.
        self.assertEqual(hybrid_candidates, original_snapshot)
        self.assertEqual([item["score"] for item in hybrid_candidates], original_scores)
        for returned_item in reranked:
            for orig_item in hybrid_candidates:
                self.assertIsNot(returned_item, orig_item)

    def test_unknown_method_and_invalid_inputs_raise_clear_errors(self) -> None:
        self.assertTrue(issubclass(UnknownRetrievalMethodError, RetrievalDispatcherError))

        dispatcher = RetrievalDispatcher(
            bm25_retriever=_StubRetriever([]),
            dense_retriever=_StubRetriever([]),
            hybrid_retriever=_StubRetriever([]),
            reranker=_SpyReranker(),
        )
        db = object()

        for bad_method in ("", "   ", "semantic", "rerank_only", None, 123):
            with self.assertRaises(UnknownRetrievalMethodError):
                dispatcher.retrieve(bad_method, "question", db, user_id=self.user_id)  # type: ignore[arg-type]

        for bad_q in ("", "   ", None):
            with self.assertRaises(ValueError):
                dispatcher.retrieve("bm25", bad_q, db, user_id=self.user_id)  # type: ignore[arg-type]

        for bad_k in (0, -2, True, "5"):
            with self.assertRaises(ValueError):
                RetrievalDispatcher(
                    _StubRetriever(), _StubRetriever(), _StubRetriever(), _SpyReranker(),
                    default_top_k=bad_k,  # type: ignore[arg-type]
                )
            with self.assertRaises(ValueError):
                RetrievalDispatcher(
                    _StubRetriever(), _StubRetriever(), _StubRetriever(), _SpyReranker(),
                    default_candidate_k=bad_k,  # type: ignore[arg-type]
                )
            with self.assertRaises(ValueError):
                dispatcher.retrieve("bm25", "q", db, user_id=self.user_id, top_k=bad_k)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                dispatcher.retrieve("hybrid_rerank", "q", db, user_id=self.user_id, candidate_k=bad_k)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            dispatcher.retrieve("dense", "q", db, user_id=self.user_id, doc_id="   ")

    def test_component_failures_surface_as_dispatcher_error(self) -> None:
        db = object()

        d_bm25_fail = RetrievalDispatcher(
            bm25_retriever=_StubRetriever(error=BM25RetrievalError("pg down")),
            dense_retriever=_StubRetriever([]),
            hybrid_retriever=_StubRetriever([]),
            reranker=_SpyReranker(),
        )
        with self.assertRaises(RetrievalDispatcherError):
            d_bm25_fail.retrieve("bm25", "q", db, user_id=self.user_id)

        d_dense_fail = RetrievalDispatcher(
            bm25_retriever=_StubRetriever([]),
            dense_retriever=_StubRetriever(error=DenseRetrievalError("qdrant down")),
            hybrid_retriever=_StubRetriever([]),
            reranker=_SpyReranker(),
        )
        with self.assertRaises(RetrievalDispatcherError):
            d_dense_fail.retrieve("dense", "q", db, user_id=self.user_id)

        d_hybrid_fail = RetrievalDispatcher(
            bm25_retriever=_StubRetriever([]),
            dense_retriever=_StubRetriever([]),
            hybrid_retriever=_StubRetriever(error=HybridRetrievalError("rrf fail")),
            reranker=_SpyReranker(),
        )
        with self.assertRaises(RetrievalDispatcherError):
            d_hybrid_fail.retrieve("hybrid", "q", db, user_id=self.user_id)
        with self.assertRaises(RetrievalDispatcherError):
            d_hybrid_fail.retrieve("hybrid_rerank", "q", db, user_id=self.user_id)

        d_rerank_fail = RetrievalDispatcher(
            bm25_retriever=_StubRetriever([]),
            dense_retriever=_StubRetriever([]),
            hybrid_retriever=_StubRetriever([_passage("c1")]),
            reranker=_SpyReranker(error=RerankingError("cross-encoder failed")),
        )
        with self.assertRaises(RetrievalDispatcherError):
            d_rerank_fail.retrieve("hybrid_rerank", "q", db, user_id=self.user_id)


if __name__ == "__main__":
    unittest.main()
