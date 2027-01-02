"""Offline Stage 11.1 tests for multi-document doc_ids filtering and balanced retrieval."""

from __future__ import annotations

import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from pydantic import ValidationError
from qdrant_client.http import models as qmodels
from sqlalchemy import event
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent import (  # noqa: E402
    BaseEvidenceGrader,
    BaseQueryRewriter,
    EvidenceGradingResult,
    create_agent_workflow,
    create_initial_state,
)
from app.api.schemas import MessageCreateRequest  # noqa: E402
from app.citations.verifier import CitationVerifier  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import Conversation, Document, DocumentChunk, User  # noqa: E402
from app.db.session import create_db_engine  # noqa: E402
from app.ingestion.pipeline import (  # noqa: E402
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_PROCESSING,
)
from app.llm.base import BaseLLM  # noqa: E402
from app.retrieval import (  # noqa: E402
    MAX_CANDIDATE_K,
    MAX_SELECTED_DOC_IDS,
    MAX_TOTAL_PASSAGES,
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
    InvalidDocumentSelectionError,
    MissingTenantContextError,
    MultiDocNotFoundError,
    QdrantVectorStore,
    RetrievalDispatcher,
    normalize_document_filters,
    retrieve_balanced_by_documents,
)
from app.retrieval.tenant import matches_qdrant_filter  # noqa: E402
from app.services.conversations import generate_conversation_turn  # noqa: E402


class _KeywordEmbedder:
    """Deterministic unit-vector embedder keyed by doc marker tokens."""

    batch_size = 8

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros((384,), dtype=np.float32)
        lowered = text.lower()
        if "alpha" in lowered:
            vec[0] += 1.0
        if "beta" in lowered:
            vec[1] += 1.0
        if "gamma" in lowered:
            vec[2] += 1.0
        if "secret" in lowered or "bob" in lowered:
            vec[3] += 1.2
        if "shared" in lowered:
            vec[4] += 1.0
        if np.linalg.norm(vec) == 0.0:
            vec[5] = 1.0
        return vec / float(np.linalg.norm(vec))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class _StrictFilterQdrantClient:
    """In-memory Qdrant mock enforcing Filter semantics and recording all filters."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.query_filters: list[qmodels.Filter | None] = []

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(self, collection_name: str, vectors_config: qmodels.VectorParams) -> None:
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

    def upsert(self, collection_name: str, points: list[qmodels.PointStruct], wait: bool = True) -> None:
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
        self.query_filters.append(query_filter)
        store = self.collections[collection_name]["points"]
        q_vec = np.asarray(query, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec) or 1.0

        scored = []
        for point in store.values():
            if not matches_qdrant_filter(point.payload, query_filter):
                continue
            p_vec = np.asarray(point.vector, dtype=np.float32)
            p_norm = np.linalg.norm(p_vec) or 1.0
            score = float(np.dot(q_vec, p_vec) / (q_norm * p_norm))
            scored.append(SimpleNamespace(id=point.id, score=score, payload=dict(point.payload)))

        scored.sort(key=lambda item: item.score, reverse=True)
        return SimpleNamespace(points=scored[:limit])

    def delete(self, collection_name: str, points_selector: qmodels.FilterSelector, wait: bool = True) -> None:
        store = self.collections[collection_name]["points"]
        target_doc_id = points_selector.filter.must[0].match.value
        for pid in [p for p, pt in store.items() if pt.payload.get("doc_id") == target_doc_id]:
            del store[pid]


class _LeakyVectorStore:
    """Simulates a buggy/compromised Qdrant returning unselected & other-tenant chunks."""

    def __init__(self, leaked_hits: list[dict[str, Any]]) -> None:
        self.leaked_hits = leaked_hits
        self.seen_calls: list[dict[str, Any]] = []

    def search(self, query_vector: Any, top_k: int = 5, doc_id: str | None = None, **kwargs: Any) -> list[dict[str, Any]]:
        self.seen_calls.append({"top_k": top_k, "doc_id": doc_id, **kwargs})
        return list(self.leaked_hits)


class _RogueReranker:
    """Simulates a buggy reranker trying to smuggle an unselected document passage."""

    def __init__(self, rogue_passage: dict[str, Any]) -> None:
        self.rogue_passage = rogue_passage

    def rerank(self, query: str, passages: Any, *, top_k: int | None = None) -> list[dict[str, Any]]:
        out = [dict(p) for p in passages]
        out.insert(0, dict(self.rogue_passage))
        return out[:top_k] if top_k is not None else out


class _DeterministicScorerModel:
    """Scores passages deterministically for real CrossEncoderReranker integration."""

    def predict(self, pairs: list[tuple[str, str]], **_kwargs: Any) -> list[float]:
        scores: list[float] = []
        for _, text in pairs:
            lowered = text.lower()
            if "beta" in lowered:
                scores.append(9.0)
            elif "alpha" in lowered:
                scores.append(8.0)
            else:
                scores.append(1.0)
        return scores


class _RetryGrader(BaseEvidenceGrader):
    def __init__(self) -> None:
        self.calls = 0

    def grade(self, question: str, passages: Any) -> EvidenceGradingResult:
        self.calls += 1
        if self.calls == 1:
            return {
                "grade": "insufficient",
                "reason": "Retry once to test doc_ids preservation.",
                "relevant_chunk_ids": [],
            }
        return {
            "grade": "sufficient",
            "reason": "Sufficient evidence.",
            "relevant_chunk_ids": [p["chunk_id"] for p in passages],
        }


class _RetryRewriter(BaseQueryRewriter):
    def rewrite(self, original_question: str, current_query: str, query_history: Any, grade_reason: str) -> str:
        return f"{current_query} comparison details"


class _StubLLM(BaseLLM):
    def generate_answer(self, question: str, passages: Any) -> str:
        if len(passages) >= 2:
            return "Paper one shows X [1], while paper two shows Y [2]."
        return "Paper evidence shows X [1]."


class TestStage111MultiDocRetrieval(unittest.TestCase):
    """Verify multi-document filtering and balanced retrieval with strict isolation."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_dir.cleanup)
        self.tmp_path = Path(self.tmp_dir.name)
        self.db_path = self.tmp_path / "stage11_1.db"
        self.engine = create_db_engine(f"sqlite:///{self.db_path}")
        self.addCleanup(self.engine.dispose)

        @event.listens_for(self.engine, "connect")
        def _fk_on(dbapi_conn, _record) -> None:
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        Base.metadata.create_all(self.engine)
        self.SessionFactory = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

        with self.SessionFactory() as db:
            self.alice = User(
                email="alice-11@retrieveiq.local",
                password_hash="!test!",
                is_active=True,
                role="user",
            )
            self.bob = User(
                email="bob-11@retrieveiq.local",
                password_hash="!test!",
                is_active=True,
                role="user",
            )
            db.add_all([self.alice, self.bob])
            db.commit()
            db.refresh(self.alice)
            db.refresh(self.bob)

        self.embedder = _KeywordEmbedder()
        self.qdrant_client = _StrictFilterQdrantClient()
        self.vector_store = QdrantVectorStore(
            collection_name="retrieveiq_chunks",
            vector_size=384,
            client=self.qdrant_client,
        )
        self.vector_store.ensure_collection()

        qdrant_records: list[dict[str, Any]] = []
        with self.SessionFactory() as db:
            completed_specs: list[tuple[str, str, uuid.UUID | None, bool, list[str]]] = [
                (
                    "doc_alpha",
                    "Alpha Transformer Study",
                    self.alice.id,
                    False,
                    ["alpha tokenshared metric benchmark accuracy 91 percent compared."],
                ),
                (
                    "doc_beta",
                    "Beta Retrieval Study",
                    self.alice.id,
                    False,
                    ["beta tokenshared metric benchmark accuracy 84 percent compared."],
                ),
                (
                    "doc_gamma",
                    "Gamma Adaptation Study",
                    self.alice.id,
                    False,
                    ["gamma tokenshared metric rank evaluation."],
                ),
                (
                    "doc_shared",
                    "Shared Transformer Paper",
                    None,
                    True,
                    ["shared tokenshared public transformer baseline evidence."],
                ),
                (
                    "doc_bob_secret",
                    "Bob Confidential Paper",
                    self.bob.id,
                    False,
                    ["secret bob tokenshared confidential metrics."],
                ),
                (
                    "doc_heavy",
                    "Heavy Multi-Chunk Paper",
                    self.alice.id,
                    False,
                    [
                        "heavy balancedevidence conclusion section chunk zero top relevance.",
                        "heavy balancedevidence conclusion section chunk one second match.",
                        "heavy balancedevidence conclusion section chunk two third match.",
                        "heavy balancedevidence conclusion section chunk three fourth match.",
                    ],
                ),
                (
                    "doc_light",
                    "Light Concise Paper",
                    self.alice.id,
                    False,
                    ["light balancedevidence conclusion concise single chunk."],
                ),
            ]

            for did, title, owner_uid, shared_flag, texts in completed_specs:
                folder = "papers" if shared_flag else f"uploads/{owner_uid}"
                doc = Document(
                    user_id=owner_uid,
                    is_shared=shared_flag,
                    doc_id=did,
                    title=title,
                    filename=f"{did}.pdf",
                    file_path=f"backend/data/{folder}/{did}.pdf",
                    page_count=1,
                    status=STATUS_COMPLETED,
                )
                db.add(doc)
                db.flush()
                for c_idx, txt in enumerate(texts):
                    cid = f"{did}_p0001_c{c_idx:04d}_{c_idx:04x}"
                    db.add(
                        DocumentChunk(
                            chunk_id=cid,
                            document_id=doc.id,
                            doc_id=did,
                            page=1,
                            text=txt,
                        )
                    )
                    qdrant_records.append(
                        {
                            "chunk_id": cid,
                            "doc_id": did,
                            "page": 1,
                            "user_id": str(owner_uid) if owner_uid is not None else None,
                            "is_shared": shared_flag,
                            "text": txt,
                        }
                    )

            # Legacy unowned unshared doc (must fail closed)
            legacy_doc = Document(
                user_id=None,
                is_shared=False,
                doc_id="doc_legacy_unowned",
                title="Legacy Unowned Paper",
                filename="legacy.pdf",
                file_path="backend/data/uploads/legacy.pdf",
                page_count=1,
                status=STATUS_COMPLETED,
            )
            db.add(legacy_doc)
            db.flush()
            db.add(
                DocumentChunk(
                    chunk_id="doc_legacy_unowned_p0001_c0000_0001",
                    document_id=legacy_doc.id,
                    doc_id="doc_legacy_unowned",
                    page=1,
                    text="tokenshared legacy orphan chunk content",
                )
            )
            qdrant_records.append(
                {
                    "chunk_id": "doc_legacy_unowned_p0001_c0000_0001",
                    "doc_id": "doc_legacy_unowned",
                    "page": 1,
                    "user_id": None,
                    "is_shared": False,
                    "text": "tokenshared legacy orphan chunk content",
                }
            )

            # Alice incomplete/processing/failed documents
            for did, st in [
                ("doc_pending", STATUS_PENDING),
                ("doc_processing", STATUS_PROCESSING),
                ("doc_failed", STATUS_FAILED),
            ]:
                d = Document(
                    user_id=self.alice.id,
                    is_shared=False,
                    doc_id=did,
                    title=f"Incomplete {st}",
                    filename=f"{did}.pdf",
                    file_path=f"backend/data/uploads/{self.alice.id}/{did}.pdf",
                    page_count=1,
                    status=st,
                )
                db.add(d)
                db.flush()
                db.add(
                    DocumentChunk(
                        chunk_id=f"{did}_p0001_c0000_0001",
                        document_id=d.id,
                        doc_id=did,
                        page=1,
                        text=f"tokenshared {st} chunk text",
                    )
                )

            db.commit()

        vecs = self.embedder.embed_documents([r["text"] for r in qdrant_records])
        self.vector_store.upsert_chunks(qdrant_records, vecs)

        self.bm25 = BM25Retriever(
            default_top_k=10,
            session_factory=self.SessionFactory,
        )
        self.dense = DenseRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            default_top_k=10,
        )
        self.hybrid = HybridRetriever(
            bm25_retriever=self.bm25,
            dense_retriever=self.dense,
            default_top_k=10,
            candidate_k=20,
        )
        self.reranker = CrossEncoderReranker(
            model_loader=lambda *_args, **_kwargs: _DeterministicScorerModel()
        )
        self.dispatcher = RetrievalDispatcher(
            bm25_retriever=self.bm25,
            dense_retriever=self.dense,
            hybrid_retriever=self.hybrid,
            reranker=self.reranker,
            default_top_k=10,
            default_candidate_k=20,
        )

    def test_normalization_dedup_mutual_exclusion_and_schema_validation(self) -> None:
        self.assertEqual(
            normalize_document_filters(doc_id=" doc_alpha "),
            ("doc_alpha", None),
        )
        self.assertEqual(
            normalize_document_filters(
                doc_ids=[" doc_beta ", "doc_alpha", "doc_beta", "doc_shared"]
            ),
            (None, ("doc_beta", "doc_alpha", "doc_shared")),
        )

        # Mutual exclusion
        with self.assertRaises(ValueError):
            normalize_document_filters(doc_id="doc_alpha", doc_ids=["doc_beta"])

        # Empty, malformed, bare string, and excessive selections rejected
        for bad in [[], ["  "], ["doc_alpha", 123], "doc_alpha", {"a": "b"}, [f"d_{i}" for i in range(MAX_SELECTED_DOC_IDS + 1)]]:
            with self.assertRaises(ValueError):
                normalize_document_filters(doc_ids=bad)  # type: ignore[arg-type]

        # Pydantic MessageCreateRequest validation mirrors same guarantees
        req = MessageCreateRequest(
            content="Compare papers",
            doc_ids=[" doc_a ", "doc_b", "doc_a"],
        )
        self.assertEqual(req.doc_ids, ["doc_a", "doc_b"])
        self.assertIsNone(req.doc_id)

        with self.assertRaises(ValidationError):
            MessageCreateRequest(content="Conflict", doc_id="doc_a", doc_ids=["doc_b"])

        with self.assertRaises(ValidationError):
            MessageCreateRequest(content="Too many", doc_ids=[f"d_{i}" for i in range(6)])

    def test_single_doc_id_backward_compatibility(self) -> None:
        with self.SessionFactory() as db:
            for method in ("bm25", "dense", "hybrid", "hybrid_rerank"):
                results = self.dispatcher.retrieve(
                    method,
                    "tokenshared metric",
                    db_session=db,
                    user_id=self.alice.id,
                    top_k=5,
                    doc_id="doc_alpha",
                )
                self.assertGreaterEqual(len(results), 1)
                self.assertTrue(all(p["doc_id"] == "doc_alpha" for p in results))

    def test_qdrant_match_any_and_mandatory_tenant_filter_preserved(self) -> None:
        self.qdrant_client.query_filters.clear()
        with self.SessionFactory() as db:
            hits = self.dense.retrieve(
                "tokenshared alpha beta",
                db_session=db,
                user_id=self.alice.id,
                top_k=10,
                doc_ids=["doc_alpha", "doc_shared", "doc_bob_secret"],
            )

        self.assertEqual({p["doc_id"] for p in hits}, {"doc_alpha", "doc_shared"})
        self.assertEqual(len(self.qdrant_client.query_filters), 1)
        sent_filter = self.qdrant_client.query_filters[0]
        assert sent_filter is not None
        assert sent_filter.must is not None

        # Must clause 0 is build_tenant_filter (user_id == alice OR is_shared == True)
        tenant_clause = sent_filter.must[0]
        self.assertIsInstance(tenant_clause, qmodels.Filter)
        assert isinstance(tenant_clause, qmodels.Filter)
        self.assertTrue(tenant_clause.should)

        # Must clause 1 is FieldCondition(key="doc_id", match=MatchAny(...))
        doc_clause = sent_filter.must[1]
        self.assertIsInstance(doc_clause, qmodels.FieldCondition)
        assert isinstance(doc_clause, qmodels.FieldCondition)
        self.assertEqual(doc_clause.key, "doc_id")
        self.assertIsInstance(doc_clause.match, qmodels.MatchAny)
        assert isinstance(doc_clause.match, qmodels.MatchAny)
        self.assertEqual(doc_clause.match.any, ["doc_alpha", "doc_shared", "doc_bob_secret"])

    def test_dense_sql_hydration_filters_doc_ids_and_ownership_independently(self) -> None:
        with self.SessionFactory() as db:
            bob_cid = db.query(DocumentChunk.chunk_id).filter_by(doc_id="doc_bob_secret").scalar()
            gamma_cid = db.query(DocumentChunk.chunk_id).filter_by(doc_id="doc_gamma").scalar()
            legacy_cid = db.query(DocumentChunk.chunk_id).filter_by(doc_id="doc_legacy_unowned").scalar()
            alpha_cid = db.query(DocumentChunk.chunk_id).filter_by(doc_id="doc_alpha").scalar()

            leaky_store = _LeakyVectorStore(
                leaked_hits=[
                    {"chunk_id": bob_cid, "doc_id": "doc_bob_secret", "page": 1, "score": 0.99},
                    {"chunk_id": gamma_cid, "doc_id": "doc_gamma", "page": 1, "score": 0.98},
                    {"chunk_id": legacy_cid, "doc_id": "doc_legacy_unowned", "page": 1, "score": 0.97},
                    {"chunk_id": alpha_cid, "doc_id": "doc_alpha", "page": 1, "score": 0.70},
                ]
            )
            leaky_dense = DenseRetriever(
                embedder=self.embedder,
                vector_store=leaky_store,  # type: ignore[arg-type]
                default_top_k=10,
            )
            results = leaky_dense.retrieve(
                "tokenshared",
                db_session=db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_bob_secret", "doc_legacy_unowned"],
            )

        self.assertEqual([r["doc_id"] for r in results], ["doc_alpha"])
        self.assertEqual(leaky_store.seen_calls[0]["doc_ids"], ["doc_alpha", "doc_bob_secret", "doc_legacy_unowned"])

    def test_bm25_filters_doc_ids_before_scoring_and_preserves_tenant_cache(self) -> None:
        with self.SessionFactory() as db:
            # Prime Alice and Bob tenant caches
            alice_all = self.bm25.retrieve("tokenshared", db_session=db, user_id=self.alice.id)
            bob_all = self.bm25.retrieve("tokenshared", db_session=db, user_id=self.bob.id)
            self.assertNotIn("doc_bob_secret", {p["doc_id"] for p in alice_all})
            self.assertIn("doc_bob_secret", {p["doc_id"] for p in bob_all})

            # Selected doc_ids restricts results to doc_alpha + doc_beta and excludes doc_gamma/doc_bob_secret/doc_legacy
            selected = self.bm25.retrieve(
                "tokenshared metric",
                db_session=db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_beta", "doc_bob_secret", "doc_legacy_unowned"],
            )
            self.assertEqual({p["doc_id"] for p in selected}, {"doc_alpha", "doc_beta"})

            # Selecting only Bob's private doc + legacy doc must fail closed (empty for Alice)
            denied = self.bm25.retrieve(
                "tokenshared",
                db_session=db,
                user_id=self.alice.id,
                doc_ids=["doc_bob_secret", "doc_legacy_unowned"],
            )
            self.assertEqual(denied, [])

            # Tenant cache for Alice remains intact when querying again unfiltered
            alice_after = self.bm25.retrieve("tokenshared", db_session=db, user_id=self.alice.id)
            self.assertEqual({p["doc_id"] for p in alice_after}, {p["doc_id"] for p in alice_all})

    def test_hybrid_and_rerank_preserve_doc_ids_and_block_rogue_reranker(self) -> None:
        with self.SessionFactory() as db:
            for method in ("hybrid", "hybrid_rerank"):
                results = self.dispatcher.retrieve(
                    method,
                    "tokenshared metric",
                    db_session=db,
                    user_id=self.alice.id,
                    top_k=5,
                    doc_ids=["doc_alpha", "doc_beta"],
                )
                self.assertEqual({p["doc_id"] for p in results}, {"doc_alpha", "doc_beta"})

            rogue_dispatcher = RetrievalDispatcher(
                bm25_retriever=self.bm25,
                dense_retriever=self.dense,
                hybrid_retriever=self.hybrid,
                reranker=_RogueReranker(
                    rogue_passage={
                        "chunk_id": "rogue_unselected_1",
                        "doc_id": "doc_bob_secret",
                        "document_title": "Bob Confidential Paper",
                        "page": 1,
                        "text": "secret smuggled",
                        "score": 99.0,
                    }
                ),
                default_top_k=10,
                default_candidate_k=20,
            )
            guarded = rogue_dispatcher.retrieve(
                "hybrid_rerank",
                "tokenshared metric",
                db_session=db,
                user_id=self.alice.id,
                top_k=5,
                doc_ids=["doc_alpha", "doc_beta"],
            )
            self.assertNotIn("doc_bob_secret", {p["doc_id"] for p in guarded})
            self.assertEqual({p["doc_id"] for p in guarded}, {"doc_alpha", "doc_beta"})

    def test_balanced_multi_doc_retrieval_prevents_monopolization_and_preserves_provenance(self) -> None:
        with self.SessionFactory() as db:
            result = retrieve_balanced_by_documents(
                "balancedevidence conclusion",
                db_session=db,
                dispatcher=self.dispatcher,
                user_id=self.alice.id,
                doc_ids=["doc_heavy", "doc_light", "doc_heavy"],  # duplicate normalized
                method="bm25",
                top_k_per_doc=2,
            )

        self.assertEqual(result["selected_doc_ids"], ["doc_heavy", "doc_light"])
        self.assertEqual(len(result["documents"]), 2)
        self.assertEqual(result["per_doc_counts"]["doc_heavy"], 2)
        self.assertEqual(result["per_doc_counts"]["doc_light"], 1)

        # Round-robin order alternates doc_heavy[0], doc_light[0], doc_heavy[1]
        merged_doc_ids = [p["doc_id"] for p in result["passages"]]
        self.assertEqual(merged_doc_ids, ["doc_heavy", "doc_light", "doc_heavy"])

        # Deduplicated by chunk_id and preserves provenance fields + excerpt
        chunk_ids = [p["chunk_id"] for p in result["passages"]]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))
        for p in result["passages"]:
            self.assertTrue(p["document_title"])
            self.assertTrue(p["doc_id"])
            self.assertTrue(p["chunk_id"])
            self.assertGreaterEqual(p["page"], 1)
            self.assertEqual(p["excerpt"], p["text"])
            self.assertTrue(p["excerpt"].strip())

        # With max_total_passages cap=3 across 2 docs (3 chunks + 1 chunk), round-robin includes both docs
        with self.SessionFactory() as db:
            capped = retrieve_balanced_by_documents(
                "balancedevidence conclusion",
                db_session=db,
                dispatcher=self.dispatcher,
                user_id=self.alice.id,
                doc_ids=["doc_heavy", "doc_light"],
                method="bm25",
                top_k_per_doc=3,
                max_total_passages=3,
            )
        self.assertEqual([p["doc_id"] for p in capped["passages"]], ["doc_heavy", "doc_light", "doc_heavy"])

    def test_balanced_multi_doc_validation_uniform_404_for_missing_private_legacy_and_incomplete(self) -> None:
        with self.SessionFactory() as db:
            # Too few (< 2 unique), empty, malformed, excessive (> 5)
            for invalid in ([], ["doc_alpha"], ["doc_alpha", "doc_alpha"], ["doc_alpha", ""], "doc_alpha", [f"d{i}" for i in range(6)]):
                with self.assertRaises(InvalidDocumentSelectionError):
                    retrieve_balanced_by_documents(
                        "question",
                        db,
                        self.dispatcher,
                        user_id=self.alice.id,
                        doc_ids=invalid,  # type: ignore[arg-type]
                    )

            with self.assertRaises(MissingTenantContextError):
                retrieve_balanced_by_documents(
                    "question",
                    db,
                    self.dispatcher,
                    user_id=None,
                    doc_ids=["doc_alpha", "doc_beta"],
                )

            # Missing, other user's private, legacy unowned, pending/processing/failed MUST share identical message
            expected_messages: set[str] = set()
            for bad_pair in [
                ["doc_alpha", "nonexistent_doc"],
                ["doc_alpha", "doc_bob_secret"],
                ["doc_alpha", "doc_legacy_unowned"],
                ["doc_alpha", "doc_pending"],
                ["doc_alpha", "doc_processing"],
                ["doc_alpha", "doc_failed"],
            ]:
                with self.assertRaises(MultiDocNotFoundError) as ctx:
                    retrieve_balanced_by_documents(
                        "tokenshared",
                        db,
                        self.dispatcher,
                        user_id=self.alice.id,
                        doc_ids=bad_pair,
                    )
                expected_messages.add(str(ctx.exception))

            self.assertEqual(len(expected_messages), 1)

    def test_agent_retries_and_conversation_turn_preserve_doc_ids_restriction(self) -> None:
        recorded_calls: list[dict[str, Any]] = []
        inner_dispatcher = self.dispatcher

        class _SpyDispatcher:
            def retrieve(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                recorded_calls.append(dict(kwargs))
                return inner_dispatcher.retrieve(*args, **kwargs)

        workflow = create_agent_workflow(
            dispatcher=_SpyDispatcher(),
            grader=_RetryGrader(),
            rewriter=_RetryRewriter(),
            llm=_StubLLM(),
            verifier=CitationVerifier(),
        )

        with self.SessionFactory() as db:
            final_state = workflow.invoke(
                create_initial_state(
                    "tokenshared metric",
                    user_id=self.alice.id,
                    doc_ids=["doc_alpha", "doc_shared"],
                    max_retries=1,
                ),
                config={
                    "configurable": {
                        "db_session": db,
                        "authenticated_user_id": str(self.alice.id),
                    }
                },
            )

        self.assertEqual(len(recorded_calls), 2)
        for call in recorded_calls:
            self.assertEqual(call["doc_ids"], ["doc_alpha", "doc_shared"])
            self.assertIsNone(call["doc_id"])

        self.assertEqual(final_state["doc_ids"], ["doc_alpha", "doc_shared"])
        pool_doc_ids = {p["doc_id"] for p in final_state["retrieved_chunk_pool"].values()}
        self.assertTrue(pool_doc_ids.issubset({"doc_alpha", "doc_shared"}))
        self.assertNotIn("doc_bob_secret", pool_doc_ids)
        self.assertNotIn("doc_gamma", pool_doc_ids)

        # Conversation service end-to-end persistence with doc_ids
        with self.SessionFactory() as db:
            convo = Conversation(user_id=self.alice.id, title="Multi-doc Thread")
            db.add(convo)
            db.commit()
            db.refresh(convo)

            turn = generate_conversation_turn(
                db,
                conversation_id=convo.id,
                user_id=self.alice.id,
                role="user",
                content="tokenshared metric comparison",
                dispatcher=self.dispatcher,
                grader=_RetryGrader(),
                rewriter=_RetryRewriter(),
                llm=_StubLLM(),
                verifier=CitationVerifier(),
                doc_ids=["doc_alpha", "doc_beta"],
                max_retries=1,
            )
            self.assertFalse(turn["abstained"])
            cited_docs = {c["doc_id"] for c in turn["citations"]}
            self.assertTrue(cited_docs)
            self.assertTrue(cited_docs.issubset({"doc_alpha", "doc_beta"}))

    def test_candidate_k_and_max_total_passages_bounds_before_dispatch(self) -> None:
        self.assertEqual(MAX_CANDIDATE_K, 50)
        self.assertEqual(MAX_TOTAL_PASSAGES, 25)

        dispatch_calls: list[dict[str, Any]] = []
        inner_dispatcher = self.dispatcher

        class _CountingDispatcher:
            def retrieve(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                dispatch_calls.append(dict(kwargs))
                return inner_dispatcher.retrieve(*args, **kwargs)

        spy_dispatcher = _CountingDispatcher()

        with self.SessionFactory() as db:
            # candidate_k valid boundary values: 1 and 50
            for valid_ck in (1, 50):
                dispatch_calls.clear()
                res = retrieve_balanced_by_documents(
                    "tokenshared metric",
                    db,
                    spy_dispatcher,
                    user_id=self.alice.id,
                    doc_ids=["doc_alpha", "doc_beta"],
                    method="hybrid_rerank",
                    top_k_per_doc=2,
                    candidate_k=valid_ck,
                )
                self.assertEqual(len(dispatch_calls), 2)
                self.assertTrue(all(c["candidate_k"] == valid_ck for c in dispatch_calls))
                self.assertGreaterEqual(len(res["passages"]), 1)

            # candidate_k invalid values rejected BEFORE any dispatcher.retrieve() call
            for bad_ck in (0, -1, 51, True, 1.5, "10"):
                dispatch_calls.clear()
                with self.subTest(candidate_k=bad_ck):
                    with self.assertRaises(InvalidDocumentSelectionError):
                        retrieve_balanced_by_documents(
                            "tokenshared metric",
                            db,
                            spy_dispatcher,
                            user_id=self.alice.id,
                            doc_ids=["doc_alpha", "doc_beta"],
                            candidate_k=bad_ck,  # type: ignore[arg-type]
                        )
                    self.assertEqual(dispatch_calls, [])

            # max_total_passages valid boundaries: 2 (for 2 docs) and 25
            for valid_total in (2, 25):
                dispatch_calls.clear()
                res = retrieve_balanced_by_documents(
                    "tokenshared metric",
                    db,
                    spy_dispatcher,
                    user_id=self.alice.id,
                    doc_ids=["doc_alpha", "doc_beta"],
                    method="bm25",
                    top_k_per_doc=2,
                    max_total_passages=valid_total,
                )
                self.assertEqual(len(dispatch_calls), 2)
                self.assertLessEqual(len(res["passages"]), valid_total)

            # max_total_passages invalid values rejected BEFORE any dispatcher.retrieve() call
            for bad_total in (0, -1, 26, True, 1.5, "5"):
                dispatch_calls.clear()
                with self.subTest(max_total_passages=bad_total):
                    with self.assertRaises(InvalidDocumentSelectionError):
                        retrieve_balanced_by_documents(
                            "tokenshared metric",
                            db,
                            spy_dispatcher,
                            user_id=self.alice.id,
                            doc_ids=["doc_alpha", "doc_beta"],
                            max_total_passages=bad_total,  # type: ignore[arg-type]
                        )
                    self.assertEqual(dispatch_calls, [])

            # max_total_passages below selected document count rejected BEFORE dispatch (no silent clamping)
            dispatch_calls.clear()
            with self.assertRaises(InvalidDocumentSelectionError):
                retrieve_balanced_by_documents(
                    "tokenshared metric",
                    db,
                    spy_dispatcher,
                    user_id=self.alice.id,
                    doc_ids=["doc_alpha", "doc_beta", "doc_gamma"],
                    max_total_passages=2,
                )
            self.assertEqual(dispatch_calls, [])

            # Exactly matching selected document count (e.g., 3 for 3 docs) succeeds
            dispatch_calls.clear()
            res_exact = retrieve_balanced_by_documents(
                "tokenshared metric",
                db,
                spy_dispatcher,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_beta", "doc_gamma"],
                method="bm25",
                top_k_per_doc=2,
                max_total_passages=3,
            )
            self.assertEqual(len(dispatch_calls), 3)
            self.assertEqual(len(res_exact["passages"]), 3)


if __name__ == "__main__":
    unittest.main()
