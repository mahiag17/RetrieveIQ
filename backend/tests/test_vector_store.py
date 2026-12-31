"""Unit and optional integration tests for RetrieveIQ's QdrantVectorStore."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from qdrant_client.http import models as qmodels

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ingestion.chunker import chunk_pages  # noqa: E402
from app.retrieval.vector_store import (  # noqa: E402
    ALLOWED_PAYLOAD_KEYS,
    IncompatibleCollectionError,
    QdrantVectorStore,
    VectorStoreError,
    chunk_id_to_point_id,
)


class _FakeQdrantClient:
    """In-memory fake implementing the QdrantClient methods used by QdrantVectorStore."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.upsert_calls: list[int] = []

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(
        self,
        collection_name: str,
        vectors_config: qmodels.VectorParams,
    ) -> None:
        self.collections[collection_name] = {
            "vectors_config": vectors_config,
            "points": {},
        }

    def get_collection(self, collection_name: str) -> Any:
        entry = self.collections[collection_name]
        return SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors=entry["vectors_config"])),
            points_count=len(entry["points"]),
        )

    def upsert(
        self,
        collection_name: str,
        points: list[qmodels.PointStruct],
        wait: bool = True,
    ) -> None:
        self.upsert_calls.append(len(points))
        store = self.collections[collection_name]["points"]
        for point in points:
            store[point.id] = point

    def query_points(
        self,
        collection_name: str,
        query: list[float],
        limit: int = 5,
        query_filter: qmodels.Filter | None = None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> Any:
        store = self.collections[collection_name]["points"]
        q_vec = np.asarray(query, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec) or 1.0

        def _matches_filter(payload: dict[str, Any], flt: qmodels.Filter | None) -> bool:
            if flt is None:
                return True
            if flt.must:
                for cond in flt.must:
                    if isinstance(cond, qmodels.Filter):
                        if not _matches_filter(payload, cond):
                            return False
                    elif payload.get(cond.key) != cond.match.value:
                        return False
            if flt.should:
                matched_any = False
                for cond in flt.should:
                    if isinstance(cond, qmodels.Filter):
                        if _matches_filter(payload, cond):
                            matched_any = True
                            break
                    elif payload.get(cond.key) == cond.match.value:
                        matched_any = True
                        break
                if not matched_any:
                    return False
            return True

        scored = []
        for point in store.values():
            if not _matches_filter(point.payload, query_filter):
                continue
            p_vec = np.asarray(point.vector, dtype=np.float32)
            p_norm = np.linalg.norm(p_vec) or 1.0
            score = float(np.dot(q_vec, p_vec) / (q_norm * p_norm))
            scored.append(SimpleNamespace(id=point.id, score=score, payload=dict(point.payload)))

        scored.sort(key=lambda item: item.score, reverse=True)
        return SimpleNamespace(points=scored[:limit])

    def delete(
        self,
        collection_name: str,
        points_selector: qmodels.FilterSelector,
        wait: bool = True,
    ) -> None:
        store = self.collections[collection_name]["points"]
        target_doc_id = points_selector.filter.must[0].match.value
        to_delete = [
            pid for pid, point in store.items() if point.payload.get("doc_id") == target_doc_id
        ]
        for pid in to_delete:
            del store[pid]


class TestQdrantVectorStore(unittest.TestCase):
    """Verify QdrantVectorStore behavior using an isolated fake client."""

    def test_ensure_collection_creates_and_reuses_compatible_collection(self) -> None:
        """Verify 384-dim cosine collection creation and idempotent reuse."""
        fake = _FakeQdrantClient()
        store = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=fake)

        self.assertFalse(store.collection_exists())
        status_before = store.get_collection_status()
        self.assertFalse(status_before["exists"])

        created = store.ensure_collection()
        self.assertTrue(created)
        self.assertTrue(store.collection_exists())

        status_after = store.get_collection_status()
        self.assertTrue(status_after["exists"])
        self.assertEqual(status_after["vector_size"], 384)
        self.assertEqual(status_after["distance"], "cosine")
        self.assertEqual(status_after["points_count"], 0)

        # Second call reuses existing compatible collection.
        self.assertFalse(store.ensure_collection())

    def test_ensure_collection_rejects_incompatible_dimension_or_distance(self) -> None:
        """Verify mismatched dimension or distance raises IncompatibleCollectionError."""
        fake_dim = _FakeQdrantClient()
        fake_dim.create_collection(
            "retrieveiq_chunks",
            qmodels.VectorParams(size=768, distance=qmodels.Distance.COSINE),
        )
        store_dim = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=fake_dim)
        with self.assertRaises(IncompatibleCollectionError):
            store_dim.ensure_collection()

        fake_dist = _FakeQdrantClient()
        fake_dist.create_collection(
            "retrieveiq_chunks",
            qmodels.VectorParams(size=384, distance=qmodels.Distance.DOT),
        )
        store_dist = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=fake_dist)
        with self.assertRaises(IncompatibleCollectionError):
            store_dist.ensure_collection()

    def test_batched_upsert_payload_excludes_full_text_and_preserves_phase2_ids(self) -> None:
        """Verify Qdrant stores only chunk_id, doc_id, page with deterministic IDs."""
        fake = _FakeQdrantClient()
        store = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=fake)
        store.ensure_collection()

        chunks = chunk_pages(
            [
                {"doc_id": "colbert", "page": 1, "text": "ColBERT late interaction."},
                {"doc_id": "colbert", "page": 2, "text": "MaxSim scoring over BERT tokens."},
                {"doc_id": "dpr", "page": 3, "text": "Dual-encoder dense passage retrieval."},
            ]
        )
        embeddings = np.eye(3, 384, dtype=np.float32)

        upserted = store.upsert_chunks(chunks, embeddings, batch_size=2)
        self.assertEqual(upserted, 3)
        self.assertEqual(fake.upsert_calls, [2, 1])

        stored_points = fake.collections["retrieveiq_chunks"]["points"]
        self.assertEqual(len(stored_points), 3)
        for chunk in chunks:
            pid = chunk_id_to_point_id(chunk["chunk_id"])
            self.assertIn(pid, stored_points)
            payload = stored_points[pid].payload
            self.assertEqual(set(payload.keys()), ALLOWED_PAYLOAD_KEYS)
            self.assertNotIn("text", payload)
            self.assertEqual(payload["chunk_id"], chunk["chunk_id"])
            self.assertEqual(payload["doc_id"], chunk["doc_id"])
            self.assertEqual(payload["page"], chunk["page"])

    def test_similarity_search_and_delete_by_doc_id(self) -> None:
        """Verify top_k cosine search ranking, doc_id filter, and deletion by doc_id."""
        fake = _FakeQdrantClient()
        store = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=fake)
        store.ensure_collection()

        chunks = [
            {"chunk_id": "colbert_p0001_c0000_aaa111222333", "doc_id": "colbert", "page": 1},
            {"chunk_id": "colbert_p0002_c0000_bbb111222333", "doc_id": "colbert", "page": 2},
            {"chunk_id": "dpr_p0001_c0000_ccc111222333", "doc_id": "dpr", "page": 1},
        ]
        vecs = np.zeros((3, 384), dtype=np.float32)
        vecs[0, 0] = 1.0
        vecs[1, 1] = 1.0
        vecs[2, 2] = 1.0
        store.upsert_chunks(chunks, vecs, is_shared=True)

        query = np.zeros((384,), dtype=np.float32)
        query[1] = 1.0
        results = store.search_benchmark_unrestricted(query, top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["chunk_id"], "colbert_p0002_c0000_bbb111222333")
        self.assertEqual(results[0]["doc_id"], "colbert")
        self.assertEqual(results[0]["page"], 2)
        self.assertAlmostEqual(results[0]["score"], 1.0, places=5)

        filtered = store.search_benchmark_unrestricted(query, top_k=5, doc_id="dpr")
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["doc_id"], "dpr")

        store.delete_by_doc_id("colbert")
        self.assertEqual(store.get_collection_status()["points_count"], 1)
        remaining = store.search_benchmark_unrestricted(query, top_k=5)
        self.assertEqual([r["doc_id"] for r in remaining], ["dpr"])

    def test_connection_errors_are_wrapped_in_vector_store_error(self) -> None:
        """Verify client exceptions surface as VectorStoreError."""

        class _BrokenClient:
            def collection_exists(self, _name: str) -> bool:
                raise ConnectionError("Qdrant refused connection")

        store = QdrantVectorStore(collection_name="retrieveiq_chunks", vector_size=384, client=_BrokenClient())
        with self.assertRaises(VectorStoreError) as ctx:
            store.collection_exists()
        self.assertIn("Qdrant refused connection", str(ctx.exception))


class TestQdrantOptionalIntegration(unittest.TestCase):
    """Optional live Qdrant test; skipped unless RUN_QDRANT_INTEGRATION_TESTS=1."""

    def test_live_qdrant_round_trip(self) -> None:
        if os.environ.get("RUN_QDRANT_INTEGRATION_TESTS") != "1":
            self.skipTest("Set RUN_QDRANT_INTEGRATION_TESTS=1 to run live Qdrant integration test.")

        test_collection = "retrieveiq_chunks_phase32_test"
        store = QdrantVectorStore(collection_name=test_collection, vector_size=384)
        try:
            self.assertTrue(store.ensure_collection())
            chunks = [
                {"chunk_id": "test_p0001_c0000_000000000001", "doc_id": "test_doc", "page": 1}
            ]
            vec = np.zeros((1, 384), dtype=np.float32)
            vec[0, 0] = 1.0
            self.assertEqual(store.upsert_chunks(chunks, vec, is_shared=True), 1)
            hits = store.search_benchmark_unrestricted(vec[0], top_k=1)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["chunk_id"], "test_p0001_c0000_000000000001")
            store.delete_by_doc_id("test_doc")
            self.assertEqual(store.get_collection_status()["points_count"], 0)
        finally:
            if store.collection_exists():
                store.client.delete_collection(test_collection)


if __name__ == "__main__":
    unittest.main()
