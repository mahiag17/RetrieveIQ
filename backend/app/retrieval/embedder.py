"""Lazy BGE embedding generator for RetrieveIQ document chunks and queries."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from app.config import get_settings

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIMENSION = 384
DEFAULT_BATCH_SIZE = 32
DEFAULT_DEVICE = "cpu"
DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

Float32Array = NDArray[np.float32]


class EmbeddingError(RuntimeError):
    """Raised when the embedding model fails to load or produces invalid output."""


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that a configuration parameter is a strictly positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


class EmbeddingGenerator:
    """Generates normalized float32 embeddings using Sentence Transformers.

    The underlying model is loaded lazily on the first embedding request so
    importing this module or instantiating ``EmbeddingGenerator`` never triggers
    network downloads or GPU/CPU memory allocation.
    """

    def __init__(
        self,
        model_name: str | None = None,
        embedding_dimension: int | None = None,
        batch_size: int | None = None,
        device: str | None = None,
        normalize_embeddings: bool | None = None,
        query_prefix: str | None = None,
        *,
        model_loader: Callable[[str, str], Any] | None = None,
    ) -> None:
        settings = get_settings()

        resolved_model_name = settings.embedding_model_name if model_name is None else model_name
        if not isinstance(resolved_model_name, str) or not resolved_model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        resolved_dimension = (
            settings.embedding_dimension
            if embedding_dimension is None
            else embedding_dimension
        )
        resolved_batch_size = settings.embedding_batch_size if batch_size is None else batch_size
        resolved_device = settings.embedding_device if device is None else device
        if not isinstance(resolved_device, str) or not resolved_device.strip():
            raise ValueError("device must be a non-empty string.")

        resolved_normalize = (
            settings.embedding_normalize
            if normalize_embeddings is None
            else normalize_embeddings
        )
        if not isinstance(resolved_normalize, bool):
            raise ValueError("normalize_embeddings must be a boolean.")

        resolved_prefix = (
            settings.embedding_query_prefix if query_prefix is None else query_prefix
        )
        if not isinstance(resolved_prefix, str):
            raise ValueError("query_prefix must be a string.")

        self.model_name = resolved_model_name.strip()
        self._embedding_dimension = _validate_positive_int(
            resolved_dimension, "embedding_dimension"
        )
        self.batch_size = _validate_positive_int(resolved_batch_size, "batch_size")
        self.device = resolved_device.strip()
        self.normalize_embeddings = resolved_normalize
        self.query_prefix = resolved_prefix
        self._model_loader = model_loader
        self._model: Any | None = None

    @property
    def embedding_dimension(self) -> int:
        """Return the expected embedding vector dimension (384 for BGE-small)."""
        return self._embedding_dimension

    @property
    def is_loaded(self) -> bool:
        """Return True if the underlying SentenceTransformer model is loaded."""
        return self._model is not None

    def _load_model(self) -> Any:
        """Lazily load and cache the SentenceTransformer model."""
        if self._model is not None:
            return self._model

        try:
            if self._model_loader is not None:
                model = self._model_loader(self.model_name, self.device)
            else:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load embedding model '{self.model_name}' on device '{self.device}': {exc}"
            ) from exc

        reported_dim = None
        get_dim = getattr(model, "get_sentence_embedding_dimension", None)
        if callable(get_dim):
            reported_dim = get_dim()
        if reported_dim is not None and int(reported_dim) != self._embedding_dimension:
            raise EmbeddingError(
                f"Model '{self.model_name}' reports embedding dimension {reported_dim}, "
                f"expected {self._embedding_dimension}."
            )

        self._model = model
        return self._model

    def _to_float32_matrix(self, raw_vectors: Any, expected_count: int) -> Float32Array:
        """Convert model output to a contiguous (N, D) float32 array and validate shape."""
        matrix = np.asarray(raw_vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise EmbeddingError(
                f"Expected 2D embedding matrix of shape ({expected_count}, {self._embedding_dimension}), "
                f"got shape {matrix.shape}."
            )
        if matrix.shape != (expected_count, self._embedding_dimension):
            raise EmbeddingError(
                f"Embedding output shape mismatch: expected ({expected_count}, "
                f"{self._embedding_dimension}), got {matrix.shape}."
            )
        if not np.isfinite(matrix).all():
            raise EmbeddingError("Embedding output contains non-finite values (NaN/Inf).")
        return np.ascontiguousarray(matrix, dtype=np.float32)

    def _encode_batch(self, texts: list[str]) -> Float32Array:
        """Encode a validated non-empty list of strings using the loaded model."""
        model = self._load_model()
        try:
            raw_vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Failed to generate embeddings: {exc}") from exc

        return self._to_float32_matrix(raw_vectors, expected_count=len(texts))

    def embed_documents(self, texts: Sequence[str]) -> Float32Array:
        """Generate document embeddings without query instruction prefix.

        Args:
            texts: Sequence of non-empty chunk text strings.

        Returns:
            A float32 NumPy array of shape ``(len(texts), embedding_dimension)``.
            Returns an empty array of shape ``(0, embedding_dimension)`` for empty input.

        Raises:
            TypeError: If ``texts`` is a bare string or not a sequence of strings.
            ValueError: If any element in ``texts`` is empty or whitespace-only.
            EmbeddingError: If model loading or encoding fails, or output shape is invalid.
        """
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence of strings, not a single string or non-sequence.")

        if len(texts) == 0:
            return np.empty((0, self._embedding_dimension), dtype=np.float32)

        validated: list[str] = []
        for idx, item in enumerate(texts):
            if not isinstance(item, str):
                raise TypeError(f"texts[{idx}] must be a string, got {type(item).__name__}.")
            if not item.strip():
                raise ValueError(f"texts[{idx}] must not be empty or whitespace-only.")
            validated.append(item)

        return self._encode_batch(validated)

    def embed_query(self, query: str) -> Float32Array:
        """Generate a query embedding with the BGE retrieval instruction prefix.

        Args:
            query: Non-empty user search query.

        Returns:
            A 1D float32 NumPy array of shape ``(embedding_dimension,)``.

        Raises:
            ValueError: If ``query`` is not a non-empty string.
            EmbeddingError: If model loading or encoding fails, or output shape is invalid.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        prefixed_query = f"{self.query_prefix}{query.strip()}"
        matrix = self._encode_batch([prefixed_query])
        return matrix[0]
