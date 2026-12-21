"""Unit tests for RetrieveIQ's lazy BGE EmbeddingGenerator (no model downloads)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.retrieval.embedder import (  # noqa: E402
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_MODEL_NAME,
    DEFAULT_QUERY_PREFIX,
    EmbeddingError,
    EmbeddingGenerator,
)


class _FakeSentenceTransformer:
    """Deterministic in-memory stand-in for SentenceTransformer."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.calls: list[dict[str, Any]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(
        self,
        sentences: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.calls.append(
            {
                "sentences": list(sentences),
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
                "convert_to_numpy": convert_to_numpy,
                "show_progress_bar": show_progress_bar,
            }
        )
        rows = []
        for idx, text in enumerate(sentences):
            seed = sum(ord(ch) for ch in text) + idx
            rng = np.random.default_rng(seed)
            vec = rng.uniform(0.5, 2.0, size=(self.dim,)).astype(np.float32)
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                vec = vec / norm
            rows.append(vec)
        return np.vstack(rows).astype(np.float32)


class TestEmbeddingGenerator(unittest.TestCase):
    """Verify EmbeddingGenerator lazy loading, shapes, prefixes, and validation."""

    def test_lazy_loading_does_not_load_on_init(self) -> None:
        """Verify model loader is only called on first embed request and cached."""
        load_count = 0
        fake_model = _FakeSentenceTransformer(dim=384)

        def loader(model_name: str, device: str) -> _FakeSentenceTransformer:
            nonlocal load_count
            load_count += 1
            self.assertEqual(model_name, DEFAULT_MODEL_NAME)
            self.assertEqual(device, "cpu")
            return fake_model

        embedder = EmbeddingGenerator(model_loader=loader)
        self.assertFalse(embedder.is_loaded)
        self.assertEqual(load_count, 0)
        self.assertEqual(embedder.embedding_dimension, DEFAULT_EMBEDDING_DIMENSION)

        embedder.embed_documents(["First chunk text."])
        self.assertTrue(embedder.is_loaded)
        self.assertEqual(load_count, 1)

        embedder.embed_query("What is attention?")
        self.assertEqual(load_count, 1)

    def test_embed_documents_shape_dtype_and_batching(self) -> None:
        """Verify document embeddings return (N, 384) float32 without query prefix."""
        fake_model = _FakeSentenceTransformer(dim=384)
        embedder = EmbeddingGenerator(batch_size=2, model_loader=lambda *_: fake_model)

        texts = [
            "Attention connects encoder and decoder states.",
            "BERT uses masked language modeling.",
            "RAG combines parametric and non-parametric memory.",
        ]
        vectors = embedder.embed_documents(texts)

        self.assertIsInstance(vectors, np.ndarray)
        self.assertEqual(vectors.shape, (3, 384))
        self.assertEqual(vectors.dtype, np.float32)

        self.assertEqual(len(fake_model.calls), 1)
        call = fake_model.calls[0]
        self.assertEqual(call["batch_size"], 2)
        self.assertEqual(call["sentences"], texts)
        self.assertTrue(call["normalize_embeddings"])
        self.assertTrue(call["convert_to_numpy"])

        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, np.ones(3, dtype=np.float32), atol=1e-5)

    def test_embed_query_applies_bge_prefix_and_returns_1d_float32(self) -> None:
        """Verify query embedding prepends BGE instruction prefix and returns (384,)."""
        fake_model = _FakeSentenceTransformer(dim=384)
        embedder = EmbeddingGenerator(model_loader=lambda *_: fake_model)

        vec = embedder.embed_query("  How does ColBERT compute MaxSim?  ")

        self.assertEqual(vec.shape, (384,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)
        self.assertEqual(
            fake_model.calls[0]["sentences"],
            [f"{DEFAULT_QUERY_PREFIX}How does ColBERT compute MaxSim?"],
        )

    def test_normalization_can_be_disabled(self) -> None:
        """Verify normalize_embeddings=False is forwarded to the model."""
        fake_model = _FakeSentenceTransformer(dim=384)
        embedder = EmbeddingGenerator(
            normalize_embeddings=False,
            model_loader=lambda *_: fake_model,
        )
        vectors = embedder.embed_documents(["Unnormalized vector test."])
        self.assertFalse(fake_model.calls[0]["normalize_embeddings"])
        self.assertGreater(float(np.linalg.norm(vectors[0])), 2.0)

    def test_empty_input_behavior(self) -> None:
        """Verify empty document list returns (0, 384) without loading the model."""
        load_called = False

        def loader(*_: Any) -> _FakeSentenceTransformer:
            nonlocal load_called
            load_called = True
            return _FakeSentenceTransformer()

        embedder = EmbeddingGenerator(model_loader=loader)
        empty = embedder.embed_documents([])

        self.assertEqual(empty.shape, (0, 384))
        self.assertEqual(empty.dtype, np.float32)
        self.assertFalse(load_called)

    def test_invalid_inputs_raise_clear_errors(self) -> None:
        """Verify invalid queries, document sequences, and config values fail loudly."""
        fake_model = _FakeSentenceTransformer(dim=384)
        embedder = EmbeddingGenerator(model_loader=lambda *_: fake_model)

        with self.assertRaises(TypeError):
            embedder.embed_documents("single string instead of list")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            embedder.embed_documents([123])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            embedder.embed_documents(["valid", "   "])
        with self.assertRaises(ValueError):
            embedder.embed_query("")
        with self.assertRaises(ValueError):
            embedder.embed_query("   \t\n ")
        with self.assertRaises(ValueError):
            EmbeddingGenerator(batch_size=0)
        with self.assertRaises(ValueError):
            EmbeddingGenerator(embedding_dimension=-1)

    def test_dimension_mismatch_raises_embedding_error(self) -> None:
        """Verify model reporting wrong embedding dimension raises EmbeddingError."""
        wrong_dim_model = _FakeSentenceTransformer(dim=768)
        embedder = EmbeddingGenerator(
            embedding_dimension=384,
            model_loader=lambda *_: wrong_dim_model,
        )
        with self.assertRaises(EmbeddingError):
            embedder.embed_query("test dimension check")


if __name__ == "__main__":
    unittest.main()
