"""Cross-encoder reranking for candidate passages retrieved by hybrid search."""

from __future__ import annotations

import copy
import inspect
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from app.retrieval.dense import RetrievedPassage

DEFAULT_RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_BATCH_SIZE = 16
DEFAULT_RERANKER_MAX_LENGTH = 512


class RerankerConfigurationError(ValueError):
    """Raised when CrossEncoderReranker configuration or call arguments are invalid."""


class RerankingError(RuntimeError):
    """Raised when passage validation, model loading, or cross-encoder inference fails."""


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate that a reranker setting or limit is a positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RerankerConfigurationError(
            f"{name} must be a positive integer, got {value!r}."
        )
    return value


def _invoke_model_loader(
    loader: Callable[..., Any],
    *,
    model_name: str,
    max_length: int,
    device: str | None,
) -> Any:
    """Invoke a custom model loader while adapting to its parameter signature."""
    sig = inspect.signature(loader)
    params = sig.parameters
    accepts_var_kw = any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    accepts_var_pos = any(
        param.kind == inspect.Parameter.VAR_POSITIONAL for param in params.values()
    )

    if accepts_var_kw:
        return loader(model_name, max_length=max_length, device=device)

    kwargs: dict[str, Any] = {}
    if "max_length" in params:
        kwargs["max_length"] = max_length
    if "device" in params:
        kwargs["device"] = device

    pos_params = [
        param
        for param in params.values()
        if param.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if accepts_var_pos or len(pos_params) >= 1:
        return loader(model_name, **kwargs)
    return loader(**kwargs)


def _validate_and_copy_passage(passage: Any, index: int) -> RetrievedPassage:
    """Validate a candidate passage mapping and return an isolated copy."""
    if not isinstance(passage, Mapping):
        raise RerankingError(
            f"passages[{index}] must be a mapping, got {type(passage).__name__}."
        )

    chunk_id = passage.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise RerankingError(
            f"passages[{index}] has invalid chunk_id: {chunk_id!r}."
        )

    doc_id = passage.get("doc_id")
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise RerankingError(
            f"passages[{index}] has invalid doc_id: {doc_id!r}."
        )

    document_title = passage.get("document_title")
    if not isinstance(document_title, str) or not document_title.strip():
        raise RerankingError(
            f"passages[{index}] has invalid document_title: {document_title!r}."
        )

    page = passage.get("page")
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise RerankingError(
            f"passages[{index}] must have a 1-based integer page, got {page!r}."
        )

    text = passage.get("text")
    if not isinstance(text, str) or not text.strip():
        raise RerankingError(
            f"passages[{index}] must contain non-empty passage text."
        )

    copied = copy.deepcopy(dict(passage))
    copied["chunk_id"] = chunk_id.strip()
    copied["doc_id"] = doc_id.strip()
    copied["document_title"] = document_title
    copied["page"] = page
    copied["text"] = text
    return copied  # type: ignore[return-value]


class CrossEncoderReranker:
    """Reranks candidate passages using a lazily loaded SentenceTransformers CrossEncoder."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL_NAME,
        *,
        model_loader: Callable[..., Any] | None = None,
        batch_size: int = DEFAULT_RERANKER_BATCH_SIZE,
        max_length: int = DEFAULT_RERANKER_MAX_LENGTH,
        device: str | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise RerankerConfigurationError("model_name must be a non-empty string.")
        if model_loader is not None and not callable(model_loader):
            raise RerankerConfigurationError("model_loader must be callable when provided.")
        if device is not None and (not isinstance(device, str) or not device.strip()):
            raise RerankerConfigurationError("device must be a non-empty string when provided.")

        self.model_name = model_name.strip()
        self.batch_size = _validate_positive_int(batch_size, "batch_size")
        self.max_length = _validate_positive_int(max_length, "max_length")
        self.device = device.strip() if device is not None else None
        self._model_loader = model_loader
        self._model: Any | None = None
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        """Return True if the cross-encoder model has been initialized."""
        with self._lock:
            return self._model is not None

    def _load_model(self) -> Any:
        """Lazily initialize and cache the cross-encoder model once per instance."""
        with self._lock:
            if self._model is not None:
                return self._model

            try:
                if self._model_loader is not None:
                    model = _invoke_model_loader(
                        self._model_loader,
                        model_name=self.model_name,
                        max_length=self.max_length,
                        device=self.device,
                    )
                else:
                    from sentence_transformers import CrossEncoder

                    model = CrossEncoder(
                        self.model_name,
                        max_length=self.max_length,
                        device=self.device,
                    )
            except RerankerConfigurationError:
                raise
            except Exception as exc:
                raise RerankingError(
                    f"Failed to load cross-encoder model '{self.model_name}': {exc}"
                ) from exc

            if model is None or not callable(getattr(model, "predict", None)):
                raise RerankingError(
                    f"Loaded cross-encoder '{self.model_name}' does not expose a callable predict() method."
                )

            self._model = model
            return self._model

    def rerank(
        self,
        question: str,
        passages: Sequence[RetrievedPassage | Mapping[str, Any]],
        *,
        top_k: int | None = None,
    ) -> list[RetrievedPassage]:
        """Score and rerank candidate passages for ``question``.

        Args:
            question: Non-empty user query string.
            passages: Sequence of candidate passage dictionaries (e.g., from
                ``HybridRetriever.retrieve``). Originals are never mutated.
            top_k: Optional maximum number of top-ranked passages to return.
                When ``None``, returns all reranked passages.

        Returns:
            New list of ``RetrievedPassage`` dictionaries sorted by descending
            cross-encoder score, with deterministic original-order tie-breaking.
        """
        if not isinstance(question, str) or not question.strip():
            raise RerankerConfigurationError("question must be a non-empty string.")
        normalized_question = question.strip()

        resolved_top_k: int | None = None
        if top_k is not None:
            resolved_top_k = _validate_positive_int(top_k, "top_k")

        if not isinstance(passages, Sequence) or isinstance(passages, (str, bytes, bytearray)):
            raise RerankingError(
                f"passages must be a sequence of passage mappings, got {type(passages).__name__}."
            )

        if not passages:
            return []

        copied_passages = [
            _validate_and_copy_passage(passage, idx)
            for idx, passage in enumerate(passages)
        ]

        pairs = [(normalized_question, passage["text"]) for passage in copied_passages]
        model = self._load_model()

        try:
            raw_scores = model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise RerankingError(
                f"Cross-encoder prediction failed for model '{self.model_name}': {exc}"
            ) from exc

        try:
            scores = np.asarray(raw_scores, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise RerankingError(
                f"Cross-encoder returned non-numeric scores: {exc}"
            ) from exc

        if scores.ndim == 2 and scores.shape == (len(pairs), 1):
            scores = scores.reshape(-1)

        if scores.ndim != 1 or scores.shape[0] != len(pairs):
            raise RerankingError(
                f"Cross-encoder returned invalid score shape {scores.shape}; "
                f"expected ({len(pairs)},)."
            )

        if not np.isfinite(scores).all():
            raise RerankingError(
                "Cross-encoder returned non-finite score values (NaN or Inf)."
            )

        ranked_indices = sorted(
            range(len(copied_passages)),
            key=lambda idx: (-float(scores[idx]), idx),
        )
        if resolved_top_k is not None:
            ranked_indices = ranked_indices[:resolved_top_k]

        reranked: list[RetrievedPassage] = []
        for idx in ranked_indices:
            item = copied_passages[idx]
            item["score"] = float(scores[idx])
            reranked.append(item)

        return reranked
