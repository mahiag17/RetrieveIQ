"""Qdrant vector store client for RetrieveIQ chunk embeddings."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import get_settings
from app.retrieval.tenant import (
    MissingTenantContextError,
    normalize_document_filters,
    parse_tenant_user_id,
    validate_qdrant_filter,
)

DEFAULT_UPSERT_BATCH_SIZE = 64
_POINT_ID_NAMESPACE = uuid.NAMESPACE_URL
ALLOWED_PAYLOAD_KEYS = frozenset({"chunk_id", "doc_id", "page", "user_id", "is_shared"})


class VectorStoreError(RuntimeError):
    """Raised when Qdrant operations fail or cannot connect."""


class IncompatibleCollectionError(VectorStoreError):
    """Raised when an existing Qdrant collection has mismatched vector config."""


class ChunkMetadata(TypedDict):
    """Minimal chunk provenance stored in Qdrant payloads (no full chunk text)."""

    chunk_id: str
    doc_id: str
    page: int
    user_id: str | None
    is_shared: bool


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


def _normalize_optional_payload_user_id(raw_user_id: Any, index: int) -> str | None:
    """Normalize optional UUID string for Qdrant payload storage."""
    if raw_user_id is None:
        return None
    if isinstance(raw_user_id, uuid.UUID):
        return str(raw_user_id)
    if isinstance(raw_user_id, str) and raw_user_id.strip():
        try:
            return str(uuid.UUID(raw_user_id.strip()))
        except ValueError as exc:
            raise ValueError(
                f"chunks[{index}] has invalid user_id UUID: {raw_user_id!r}."
            ) from exc
    raise ValueError(f"chunks[{index}] has invalid user_id: {raw_user_id!r}.")


def _validate_chunk_metadata(
    chunk: dict[str, Any],
    index: int,
    *,
    default_user_id: uuid.UUID | str | None = None,
    default_is_shared: bool | None = None,
) -> ChunkMetadata:
    """Validate and extract chunk metadata including ownership/sharing fields."""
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

    raw_user_id = chunk["user_id"] if "user_id" in chunk else default_user_id
    normalized_user_id = _normalize_optional_payload_user_id(raw_user_id, index)

    if "is_shared" in chunk:
        raw_is_shared = chunk["is_shared"]
    elif default_is_shared is not None:
        raw_is_shared = default_is_shared
    else:
        raw_is_shared = False

    if not isinstance(raw_is_shared, bool):
        raise ValueError(
            f"chunks[{index}] is_shared must be a boolean, got {raw_is_shared!r}."
        )

    if raw_is_shared and normalized_user_id is not None:
        raise ValueError(
            f"chunks[{index}] cannot set both is_shared=True and non-null user_id."
        )

    return {
        "chunk_id": chunk_id.strip(),
        "doc_id": doc_id.strip(),
        "page": page,
        "user_id": normalized_user_id,
        "is_shared": raw_is_shared,
    }


def build_tenant_filter(user_id: uuid.UUID | str) -> qmodels.Filter:
    """Build mandatory Qdrant filter: ``user_id == <uid> OR is_shared == True``."""
    resolved_uid = str(parse_tenant_user_id(user_id))
    return qmodels.Filter(
        should=[
            qmodels.FieldCondition(
                key="user_id",
                match=qmodels.MatchValue(value=resolved_uid),
            ),
            qmodels.FieldCondition(
                key="is_shared",
                match=qmodels.MatchValue(value=True),
            ),
        ]
    )


def _is_payload_authorized_for_user(
    payload: Mapping[str, Any],
    normalized_user_id: str,
) -> bool:
    """Defense-in-depth verification ensuring legacy or mismatched payloads are rejected."""
    raw_shared = payload.get("is_shared")
    raw_uid = payload.get("user_id")
    if raw_shared is True:
        return raw_uid is None
    if raw_shared is not False and raw_shared is not None:
        return False
    if isinstance(raw_uid, str) and raw_uid.strip():
        try:
            return str(uuid.UUID(raw_uid.strip())) == normalized_user_id
        except ValueError:
            return False
    return False


def _is_payload_shared(payload: Mapping[str, Any]) -> bool:
    """Verify Qdrant hit belongs explicitly to a shared unowned benchmark document."""
    return payload.get("is_shared") is True and payload.get("user_id") is None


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
        *,
        user_id: uuid.UUID | str | None = None,
        is_shared: bool | None = None,
    ) -> int:
        """Upsert chunk embeddings and tenant-aware provenance metadata in batches.

        Stores ``chunk_id``, ``doc_id``, ``page``, ``user_id``, and ``is_shared`` in
        Qdrant payloads. Full chunk text remains in PostgreSQL.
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
            metadata = _validate_chunk_metadata(
                chunk,
                idx,
                default_user_id=user_id,
                default_is_shared=is_shared,
            )
            points.append(
                qmodels.PointStruct(
                    id=chunk_id_to_point_id(metadata["chunk_id"]),
                    vector=vectors[idx].tolist(),
                    payload={
                        "chunk_id": metadata["chunk_id"],
                        "doc_id": metadata["doc_id"],
                        "page": metadata["page"],
                        "user_id": metadata["user_id"],
                        "is_shared": metadata["is_shared"],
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

    def _validate_search_inputs(
        self,
        query_vector: NDArray[np.float32] | Sequence[float],
        top_k: int,
        doc_id: str | None,
        query_filter: qmodels.Filter | None,
        doc_ids: Sequence[str] | None = None,
    ) -> tuple[NDArray[np.float32], str | None, tuple[str, ...] | None]:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")

        vector = np.asarray(query_vector, dtype=np.float32)
        if vector.ndim != 1 or vector.shape != (self.vector_size,):
            raise ValueError(
                f"query_vector must have shape ({self.vector_size},), got {vector.shape}."
            )
        if not np.isfinite(vector).all():
            raise ValueError("query_vector must contain only finite numeric values.")

        normalized_doc_id, normalized_doc_ids = normalize_document_filters(
            doc_id, doc_ids
        )

        if query_filter is not None:
            validate_qdrant_filter(query_filter)
        return vector, normalized_doc_id, normalized_doc_ids

    @staticmethod
    def _append_doc_conditions(
        must_conditions: list[qmodels.Condition],
        *,
        normalized_doc_id: str | None,
        normalized_doc_ids: tuple[str, ...] | None,
    ) -> set[str] | None:
        if normalized_doc_id is not None:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="doc_id",
                    match=qmodels.MatchValue(value=normalized_doc_id),
                )
            )
            return {normalized_doc_id}
        if normalized_doc_ids is not None:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="doc_id",
                    match=qmodels.MatchAny(any=list(normalized_doc_ids)),
                )
            )
            return set(normalized_doc_ids)
        return None

    def _execute_query_points(
        self,
        vector: NDArray[np.float32],
        top_k: int,
        query_filter: qmodels.Filter | None,
        *,
        authorized_user_id: str | None = None,
        require_shared_only: bool = False,
        allowed_doc_ids: set[str] | None = None,
    ) -> list[SearchResult]:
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
            if authorized_user_id is not None and not _is_payload_authorized_for_user(
                payload, authorized_user_id
            ):
                continue
            if require_shared_only and not _is_payload_shared(payload):
                continue
            hit_doc_id = str(payload["doc_id"])
            if allowed_doc_ids is not None and hit_doc_id not in allowed_doc_ids:
                continue
            results.append(
                {
                    "chunk_id": str(payload["chunk_id"]),
                    "doc_id": hit_doc_id,
                    "page": int(payload["page"]),
                    "score": float(hit.score),
                }
            )
        return results

    def search(
        self,
        query_vector: NDArray[np.float32] | Sequence[float],
        top_k: int = 5,
        doc_id: str | None = None,
        *,
        user_id: uuid.UUID | str | None = None,
        doc_ids: Sequence[str] | None = None,
        query_filter: qmodels.Filter | None = None,
    ) -> list[SearchResult]:
        """Search Qdrant enforcing ``user_id == <uid> OR is_shared == True``.

        Additional ``doc_id``, ``doc_ids``, or ``query_filter`` conditions are composed
        using logical ``AND`` and cannot replace or weaken the mandatory tenant filter.
        """
        resolved_uid = str(parse_tenant_user_id(user_id))
        vector, normalized_doc_id, normalized_doc_ids = self._validate_search_inputs(
            query_vector, top_k, doc_id, query_filter, doc_ids=doc_ids
        )

        must_conditions: list[qmodels.Condition] = [build_tenant_filter(resolved_uid)]
        allowed_doc_ids = self._append_doc_conditions(
            must_conditions,
            normalized_doc_id=normalized_doc_id,
            normalized_doc_ids=normalized_doc_ids,
        )
        if query_filter is not None:
            must_conditions.append(query_filter)

        return self._execute_query_points(
            vector,
            top_k,
            qmodels.Filter(must=must_conditions),
            authorized_user_id=resolved_uid,
            allowed_doc_ids=allowed_doc_ids,
        )

    def search_shared(
        self,
        query_vector: NDArray[np.float32] | Sequence[float],
        top_k: int = 5,
        doc_id: str | None = None,
        *,
        doc_ids: Sequence[str] | None = None,
        query_filter: qmodels.Filter | None = None,
    ) -> list[SearchResult]:
        """Search Qdrant strictly over shared benchmark documents (``is_shared == True``)."""
        vector, normalized_doc_id, normalized_doc_ids = self._validate_search_inputs(
            query_vector, top_k, doc_id, query_filter, doc_ids=doc_ids
        )

        must_conditions: list[qmodels.Condition] = [
            qmodels.FieldCondition(
                key="is_shared",
                match=qmodels.MatchValue(value=True),
            )
        ]
        allowed_doc_ids = self._append_doc_conditions(
            must_conditions,
            normalized_doc_id=normalized_doc_id,
            normalized_doc_ids=normalized_doc_ids,
        )
        if query_filter is not None:
            must_conditions.append(query_filter)

        return self._execute_query_points(
            vector,
            top_k,
            qmodels.Filter(must=must_conditions),
            require_shared_only=True,
            allowed_doc_ids=allowed_doc_ids,
        )

    def search_benchmark_unrestricted(
        self,
        query_vector: NDArray[np.float32] | Sequence[float],
        top_k: int = 5,
        doc_id: str | None = None,
        *,
        doc_ids: Sequence[str] | None = None,
        trusted_benchmark: bool = True,
    ) -> list[SearchResult]:
        """Explicit internal benchmark search without user scoping (trusted CLI use only)."""
        if trusted_benchmark is not True:
            raise MissingTenantContextError(
                "search_benchmark_unrestricted requires trusted_benchmark=True."
            )
        vector, normalized_doc_id, normalized_doc_ids = self._validate_search_inputs(
            query_vector, top_k, doc_id, None, doc_ids=doc_ids
        )
        must_conditions: list[qmodels.Condition] = []
        allowed_doc_ids = self._append_doc_conditions(
            must_conditions,
            normalized_doc_id=normalized_doc_id,
            normalized_doc_ids=normalized_doc_ids,
        )
        query_filter = qmodels.Filter(must=must_conditions) if must_conditions else None
        return self._execute_query_points(
            vector,
            top_k,
            query_filter,
            allowed_doc_ids=allowed_doc_ids,
        )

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
