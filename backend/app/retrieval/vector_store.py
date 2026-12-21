"""Qdrant vector store client for RetrieveIQ chunk embeddings."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import get_settings

DEFAULT_UPSERT_BATCH_SIZE = 64
_POINT_ID_NAMESPACE = uuid.NAMESPACE_URL
ALLOWED_PAYLOAD_KEYS = frozenset({"chunk_id", "doc_id", "page"})


class VectorStoreError(RuntimeError):
    """Raised when Qdrant operations fail or cannot connect."""


class IncompatibleCollectionError(VectorStoreError):
    """Raised when an existing Qdrant collection has mismatched vector config."""


class ChunkMetadata(TypedDict):
    """Minimal chunk provenance stored in Qdrant payloads (no full chunk text)."""

    chunk_id: str
    doc_id: str
    page: int


class SearchResult(TypedDict):
    """Similarity search result linking back to PostgreSQL via ``chunk_id``."""

    chunk_id: str
    doc_id: str
    page: int
    score: float


def chunk_id_to_point_id(chunk_id: str) -> str:
    """Derive a deterministic UUID point ID from a Phase 2 ``chunk_id``."""
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError("chunk_id must be a non-empty string.")
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, f"retrieveiq:chunk:{chunk_id.strip()}"))


def _validate_chunk_metadata(chunk: dict[str, Any], index: int) -> ChunkMetadata:
    """Validate and extract only ``chunk_id``, ``doc_id``, and ``page``."""
    if not isinstance(chunk, dict):
        raise ValueError(f"chunks[{index}] must be a dictionary.")

    chunk_id = chunk.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError(f"chunks[{index}] has invalid chunk_id: {chunk_id!r}.")

    doc_id = chunk.get("doc_id")
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError(f"chunks[{index}] has invalid doc_id: {doc_id!r}.")

    page = chunk.get("page")
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError(
            f"chunks[{index}] must have a 1-based integer page, got {page!r}."
        )

    return {
        "chunk_id": chunk_id.strip(),
        "doc_id": doc_id.strip(),
        "page": page,
    }


def _extract_vector_params(collection_info: Any) -> tuple[int, Any]:
    """Extract ``(size, distance)`` from Qdrant collection metadata."""
    config = getattr(collection_info, "config", None)
    params = getattr(config, "params", None)
    vectors = getattr(params, "vectors", None)

    if vectors is None:
        raise IncompatibleCollectionError(
            "Existing Qdrant collection does not expose vector parameters."
        )

    if isinstance(vectors, dict):
        raise IncompatibleCollectionError(
            "Existing Qdrant collection uses named vectors, expected a single unnamed vector config."
        )

    size = getattr(vectors, "size", None)
    distance = getattr(vectors, "distance", None)
    if size is None or distance is None:
        raise IncompatibleCollectionError(
            "Existing Qdrant collection is missing vector size or distance configuration."
        )
    return int(size), distance


def _normalize_distance(distance: Any) -> str:
    """Normalize Qdrant distance enum or string to lowercase name."""
    raw = getattr(distance, "value", distance)
    return str(raw).strip().lower()


class QdrantVectorStore:
    """Manages Qdrant collection lifecycle, batched upserts, search, and deletion.

    Stores only ``chunk_id``, ``doc_id``, and ``page`` in Qdrant payloads so
    PostgreSQL remains the single source of truth for full chunk text.
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        collection_name: str | None = None,
        vector_size: int | None = None,
        distance: qmodels.Distance = qmodels.Distance.COSINE,
        *,
        client: Any | None = None,
    ) -> None:
        settings = get_settings()

        self.host = settings.qdrant_host if host is None else host
        self.port = settings.qdrant_port if port is None else port
        self.collection_name = (
            settings.qdrant_collection_name if collection_name is None else collection_name
        )
        self.vector_size = settings.embedding_dimension if vector_size is None else vector_size
        self.distance = distance

        if not isinstance(self.collection_name, str) or not self.collection_name.strip():
            raise ValueError("collection_name must be a non-empty string.")
        if isinstance(self.vector_size, bool) or not isinstance(self.vector_size, int) or self.vector_size <= 0:
            raise ValueError(f"vector_size must be a positive integer, got {self.vector_size!r}.")

        self.collection_name = self.collection_name.strip()
        if client is not None:
            self.client = client
        else:
            try:
                self.client = QdrantClient(host=self.host, port=self.port)
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to initialize Qdrant client for {self.host}:{self.port}: {exc}"
                ) from exc

    def collection_exists(self) -> bool:
        """Return True if the configured collection exists in Qdrant."""
        try:
            return bool(self.client.collection_exists(self.collection_name))
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to check existence of Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

    def _verify_collection_compatibility(self) -> Any:
        """Verify an existing collection matches expected size and distance metric."""
        try:
            info = self.client.get_collection(self.collection_name)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to inspect Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

        actual_size, actual_distance = _extract_vector_params(info)
        expected_distance_name = _normalize_distance(self.distance)
        actual_distance_name = _normalize_distance(actual_distance)

        if actual_size != self.vector_size or actual_distance_name != expected_distance_name:
            raise IncompatibleCollectionError(
                f"Qdrant collection '{self.collection_name}' is incompatible: "
                f"found size={actual_size}, distance={actual_distance_name!r}; "
                f"expected size={self.vector_size}, distance={expected_distance_name!r}."
            )
        return info

    def ensure_collection(self) -> bool:
        """Create the collection if missing, or verify compatibility if it exists.

        Returns:
            True if a new collection was created, False if a compatible one already existed.

        Raises:
            IncompatibleCollectionError: If an existing collection has mismatched
                vector dimension or distance metric.
            VectorStoreError: If Qdrant communication fails.
        """
        if self.collection_exists():
            self._verify_collection_compatibility()
            return False

        try:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self.vector_size,
                    distance=self.distance,
                ),
            )
            return True
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to create Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

    def get_collection_status(self) -> dict[str, Any]:
        """Return a summary dictionary describing collection existence and configuration."""
        if not self.collection_exists():
            return {
                "collection_name": self.collection_name,
                "exists": False,
                "vector_size": None,
                "distance": None,
                "points_count": 0,
            }

        try:
            info = self.client.get_collection(self.collection_name)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to fetch status for Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

        actual_size, actual_distance = _extract_vector_params(info)
        points_count = getattr(info, "points_count", None)
        return {
            "collection_name": self.collection_name,
            "exists": True,
            "vector_size": actual_size,
            "distance": _normalize_distance(actual_distance),
            "points_count": points_count,
        }

    def upsert_chunks(
        self,
        chunks: Sequence[dict[str, Any]],
        embeddings: NDArray[np.float32] | Sequence[Sequence[float]],
        batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    ) -> int:
        """Upsert chunk embeddings and minimal provenance metadata in batches.

        Only ``chunk_id``, ``doc_id``, and ``page`` are stored in Qdrant payloads.
        Full chunk text must remain in PostgreSQL.

        Args:
            chunks: Sequence of chunk dicts containing ``chunk_id``, ``doc_id``, ``page``.
            embeddings: 2D array of shape ``(len(chunks), vector_size)``.
            batch_size: Number of points sent per Qdrant upsert request.

        Returns:
            Total number of points upserted.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")

        if len(chunks) == 0:
            return 0

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape != (len(chunks), self.vector_size):
            raise ValueError(
                f"embeddings must have shape ({len(chunks)}, {self.vector_size}), "
                f"got {vectors.shape}."
            )
        if not np.isfinite(vectors).all():
            raise ValueError("embeddings must contain only finite numeric values.")

        points: list[qmodels.PointStruct] = []
        for idx, chunk in enumerate(chunks):
            metadata = _validate_chunk_metadata(chunk, idx)
            points.append(
                qmodels.PointStruct(
                    id=chunk_id_to_point_id(metadata["chunk_id"]),
                    vector=vectors[idx].tolist(),
                    payload={
                        "chunk_id": metadata["chunk_id"],
                        "doc_id": metadata["doc_id"],
                        "page": metadata["page"],
                    },
                )
            )

        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            try:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch,
                    wait=True,
                )
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to upsert batch starting at index {start} into "
                    f"'{self.collection_name}': {exc}"
                ) from exc

        return len(points)

    def search(
        self,
        query_vector: NDArray[np.float32] | Sequence[float],
        top_k: int = 5,
        doc_id: str | None = None,
    ) -> list[SearchResult]:
        """Search Qdrant for the top-k most similar chunk vectors.

        Args:
            query_vector: 1D vector of length ``vector_size``.
            top_k: Maximum number of results to return (must be >= 1).
            doc_id: Optional document identifier filter.

        Returns:
            List of ``SearchResult`` dicts containing ``chunk_id``, ``doc_id``,
            ``page``, and ``score``.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")

        vector = np.asarray(query_vector, dtype=np.float32)
        if vector.ndim != 1 or vector.shape != (self.vector_size,):
            raise ValueError(
                f"query_vector must have shape ({self.vector_size},), got {vector.shape}."
            )
        if not np.isfinite(vector).all():
            raise ValueError("query_vector must contain only finite numeric values.")

        query_filter: qmodels.Filter | None = None
        if doc_id is not None:
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError("doc_id filter must be a non-empty string.")
            query_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="doc_id",
                        match=qmodels.MatchValue(value=doc_id.strip()),
                    )
                ]
            )

        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=vector.tolist(),
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
                with_vectors=False,
            )
            hits = response.points
        except Exception as exc:
            raise VectorStoreError(
                f"Similarity search failed on Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

        results: list[SearchResult] = []
        for hit in hits:
            payload = getattr(hit, "payload", None) or {}
            if not {"chunk_id", "doc_id", "page"}.issubset(payload.keys()):
                raise VectorStoreError(
                    f"Qdrant point {getattr(hit, 'id', '<unknown>')} is missing required payload keys."
                )
            results.append(
                {
                    "chunk_id": str(payload["chunk_id"]),
                    "doc_id": str(payload["doc_id"]),
                    "page": int(payload["page"]),
                    "score": float(hit.score),
                }
            )
        return results

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all vectors belonging to the specified ``doc_id``."""
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("doc_id must be a non-empty string.")

        doc_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="doc_id",
                    match=qmodels.MatchValue(value=doc_id.strip()),
                )
            ]
        )
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=qmodels.FilterSelector(filter=doc_filter),
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete vectors for doc_id '{doc_id}' from "
                f"'{self.collection_name}': {exc}"
            ) from exc
