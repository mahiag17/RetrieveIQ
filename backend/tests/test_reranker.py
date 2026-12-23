"""Offline unit tests for CrossEncoderReranker (no model downloads)."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.retrieval.reranker import (  # noqa: E402
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_MAX_LENGTH,
    DEFAULT_RERANKER_MODEL_NAME,
    CrossEncoderReranker,
    RerankerConfigurationError,
    RerankingError,
)


class _FakeCrossEncoder:
    """Deterministic in-memory stand-in for sentence_transformers.CrossEncoder."""

    def __init__(
        self,
        scores_by_text: dict[str, float] | None = None,
        *,
        error: Exception | None = None,
        raw_output: Any = None,
        as_column_matrix: bool = False,
    ) -> None:
        self.scores_by_text = scores_by_text or {}
        self.error = error
        self.raw_output = raw_output
        self.as_column_matrix = as_column_matrix
        self.calls: list[dict[str, Any]] = []

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> Any:
        self.calls.append(
            {
                "pairs": list(pairs),
                "batch_size": batch_size,
                "show_progress_bar": show_progress_bar,
                "convert_to_numpy": convert_to_numpy,
            }
        )
        if self.error is not None:
            raise self.error
        if self.raw_output is not None:
            return self.raw_output

        values = [float(self.scores_by_text.get(passage, 0.0)) for _, passage in pairs]
        arr = np.asarray(values, dtype=np.float32)
        if self.as_column_matrix:
            return arr.reshape(-1, 1)
        return arr


def _candidate(
    chunk_id: str,
    text: str,
    *,
    doc_id: str = "attention_is_all_you_need",
    document_title: str = "Attention Is All You Need",
    page: int = 3,
    score: float = 0.015,
) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "document_title": document_title,
        "page": page,
        "text": text,
        "score": score,
    }


class TestCrossEncoderReranker(unittest.TestCase):
    def test_pair_construction_scoring_ranking_and_metadata(self) -> None:
        c1 = _candidate("c1", "Recurrent models process sequentially.", page=2, score=0.032)
        c2 = _candidate(
            "c2",
            "The Transformer relies entirely on self-attention.",
            page=1,
            score=0.016,
        )
        c3 = _candidate("c3", "Scaled dot-product attention computes weights.", page=4, score=0.021)
        original_snapshot = copy.deepcopy([c1, c2, c3])

        fake_model = _FakeCrossEncoder(
            scores_by_text={
                c1["text"]: -1.25,
                c2["text"]: 6.75,
                c3["text"]: 3.5,
            }
        )
        reranker = CrossEncoderReranker(model_loader=lambda *_, **__: fake_model)

        question = "What is the main idea behind the Transformer architecture?"
        ranked = reranker.rerank(question, [c1, c2, c3])

        # Verify exact (question, passage_text) pairs were passed.
        self.assertEqual(
            fake_model.calls[0]["pairs"],
            [(question, c1["text"]), (question, c2["text"]), (question, c3["text"])],
        )

        # Verify descending ranking by cross-encoder score.
        self.assertEqual([item["chunk_id"] for item in ranked], ["c2", "c3", "c1"])
        self.assertAlmostEqual(ranked[0]["score"], 6.75)
        self.assertAlmostEqual(ranked[1]["score"], 3.5)
        self.assertAlmostEqual(ranked[2]["score"], -1.25)

        # Verify metadata preservation and input immutability.
        self.assertEqual(ranked[0]["doc_id"], "attention_is_all_you_need")
        self.assertEqual(ranked[0]["document_title"], "Attention Is All You Need")
        self.assertEqual(ranked[0]["page"], 1)
        self.assertEqual(ranked[0]["text"], c2["text"])
        self.assertEqual([c1, c2, c3], original_snapshot)

    def test_top_k_truncation_and_column_score_shape(self) -> None:
        passages = [
            _candidate("c1", "First passage."),
            _candidate("c2", "Second passage."),
            _candidate("c3", "Third passage."),
        ]
        fake_model = _FakeCrossEncoder(
            scores_by_text={
                "First passage.": 1.0,
                "Second passage.": 9.0,
                "Third passage.": 4.0,
            },
            as_column_matrix=True,
        )
        reranker = CrossEncoderReranker(model_loader=lambda *_, **__: fake_model)

        top2 = reranker.rerank("query", passages, top_k=2)
        self.assertEqual([p["chunk_id"] for p in top2], ["c2", "c3"])
        self.assertEqual([p["score"] for p in top2], [9.0, 4.0])

        more_than_available = reranker.rerank("query", passages, top_k=10)
        self.assertEqual(len(more_than_available), 3)

    def test_deterministic_ordering_for_equal_scores(self) -> None:
        passages = [
            _candidate("c_first", "Alpha passage", score=0.01),
            _candidate("c_second", "Beta passage", score=0.02),
            _candidate("c_third", "Gamma passage", score=0.03),
        ]
        fake_model = _FakeCrossEncoder(
            scores_by_text={
                "Alpha passage": 2.0,
                "Beta passage": 2.0,
                "Gamma passage": 2.0,
            }
        )
        reranker = CrossEncoderReranker(model_loader=lambda *_, **__: fake_model)

        ranked = reranker.rerank("tie query", passages)
        self.assertEqual(
            [item["chunk_id"] for item in ranked],
            ["c_first", "c_second", "c_third"],
        )

    def test_batch_size_forwarded_to_predict(self) -> None:
        passages = [_candidate(f"c{i}", f"Passage {i}") for i in range(5)]
        fake_model = _FakeCrossEncoder(
            scores_by_text={f"Passage {i}": float(i) for i in range(5)}
        )
        reranker = CrossEncoderReranker(
            batch_size=2,
            model_loader=lambda *_, **__: fake_model,
        )

        ranked = reranker.rerank("batch query", passages)
        self.assertEqual(len(ranked), 5)
        self.assertEqual(fake_model.calls[0]["batch_size"], 2)
        self.assertFalse(fake_model.calls[0]["show_progress_bar"])
        self.assertTrue(fake_model.calls[0]["convert_to_numpy"])

    def test_lazy_loading_and_single_initialization(self) -> None:
        load_calls: list[tuple[str, int, str | None]] = []
        fake_model = _FakeCrossEncoder(scores_by_text={"Some evidence": 4.2})

        def loader(model_name: str, max_length: int, device: str | None) -> _FakeCrossEncoder:
            load_calls.append((model_name, max_length, device))
            return fake_model

        reranker = CrossEncoderReranker(
            device="cpu",
            model_loader=loader,
        )
        self.assertFalse(reranker.is_loaded)
        self.assertEqual(len(load_calls), 0)

        # Empty passage list should not load the model.
        self.assertEqual(reranker.rerank("question", []), [])
        self.assertFalse(reranker.is_loaded)
        self.assertEqual(len(load_calls), 0)

        # First non-empty call loads once; second call reuses cached model.
        reranker.rerank("question", [_candidate("c1", "Some evidence")])
        self.assertTrue(reranker.is_loaded)
        reranker.rerank("another question", [_candidate("c1", "Some evidence")])
        self.assertEqual(len(load_calls), 1)
        self.assertEqual(
            load_calls[0],
            (DEFAULT_RERANKER_MODEL_NAME, DEFAULT_RERANKER_MAX_LENGTH, "cpu"),
        )
        self.assertEqual(reranker.batch_size, DEFAULT_RERANKER_BATCH_SIZE)

    def test_empty_and_invalid_inputs_raise_clear_exceptions(self) -> None:
        fake_model = _FakeCrossEncoder()

        # Invalid constructor settings
        for bad_name in ("", "   ", None):
            with self.assertRaises(RerankerConfigurationError):
                CrossEncoderReranker(model_name=bad_name)  # type: ignore[arg-type]

        for bad_int in (0, -2, True, "16"):
            with self.assertRaises(RerankerConfigurationError):
                CrossEncoderReranker(batch_size=bad_int)  # type: ignore[arg-type]
            with self.assertRaises(RerankerConfigurationError):
                CrossEncoderReranker(max_length=bad_int)  # type: ignore[arg-type]

        with self.assertRaises(RerankerConfigurationError):
            CrossEncoderReranker(model_loader="not_callable")  # type: ignore[arg-type]

        with self.assertRaises(RerankerConfigurationError):
            CrossEncoderReranker(device="  ")

        reranker = CrossEncoderReranker(model_loader=lambda *_, **__: fake_model)

        # Invalid question or top_k
        for bad_q in ("", "   ", None):
            with self.assertRaises(RerankerConfigurationError):
                reranker.rerank(bad_q, [_candidate("c1", "text")])  # type: ignore[arg-type]

        for bad_top_k in (0, -1, False, "5"):
            with self.assertRaises(RerankerConfigurationError):
                reranker.rerank("valid question", [_candidate("c1", "text")], top_k=bad_top_k)  # type: ignore[arg-type]

        # Invalid passages container
        for bad_container in ("not a sequence", 123, {"chunk_id": "c1"}):
            with self.assertRaises(RerankingError):
                reranker.rerank("valid", bad_container)  # type: ignore[arg-type]

        # Missing/blank text or malformed metadata
        malformed_cases = [
            "not a dict",
            _candidate("c1", ""),
            _candidate("c1", "   "),
            {"chunk_id": "c1", "doc_id": "d1", "document_title": "Title", "page": 1},
            {"chunk_id": "", "doc_id": "d1", "document_title": "Title", "page": 1, "text": "ok"},
            {"chunk_id": "c1", "doc_id": "", "document_title": "Title", "page": 1, "text": "ok"},
            {"chunk_id": "c1", "doc_id": "d1", "document_title": "", "page": 1, "text": "ok"},
            {"chunk_id": "c1", "doc_id": "d1", "document_title": "Title", "page": 0, "text": "ok"},
            {"chunk_id": "c1", "doc_id": "d1", "document_title": "Title", "page": True, "text": "ok"},
        ]
        for bad_item in malformed_cases:
            with self.assertRaises(RerankingError):
                reranker.rerank("valid question", [bad_item])  # type: ignore[list-item]

    def test_model_loading_and_inference_failures_raise_reranking_error(self) -> None:
        # Loader raises
        def broken_loader(*_args: Any, **_kwargs: Any) -> Any:
            raise OSError("network disabled")

        r_broken_load = CrossEncoderReranker(model_loader=broken_loader)
        with self.assertRaises(RerankingError):
            r_broken_load.rerank("query", [_candidate("c1", "text")])

        # Model lacks predict()
        r_no_predict = CrossEncoderReranker(model_loader=lambda: object())
        with self.assertRaises(RerankingError):
            r_no_predict.rerank("query", [_candidate("c1", "text")])

        # Model predict() raises
        r_predict_error = CrossEncoderReranker(
            model_loader=lambda: _FakeCrossEncoder(error=RuntimeError("CUDA OOM"))
        )
        with self.assertRaises(RerankingError):
            r_predict_error.rerank("query", [_candidate("c1", "text")])

        # Length mismatch
        r_bad_len = CrossEncoderReranker(
            model_loader=lambda: _FakeCrossEncoder(raw_output=np.array([1.0, 2.0]))
        )
        with self.assertRaises(RerankingError):
            r_bad_len.rerank("query", [_candidate("c1", "text")])

        # Non-finite scores (NaN / Inf)
        r_nan = CrossEncoderReranker(
            model_loader=lambda: _FakeCrossEncoder(raw_output=np.array([float("nan")]))
        )
        with self.assertRaises(RerankingError):
            r_nan.rerank("query", [_candidate("c1", "text")])

        # Non-numeric scores
        r_non_numeric = CrossEncoderReranker(
            model_loader=lambda: _FakeCrossEncoder(raw_output=["high"])
        )
        with self.assertRaises(RerankingError):
            r_non_numeric.rerank("query", [_candidate("c1", "text")])


if __name__ == "__main__":
    unittest.main()
