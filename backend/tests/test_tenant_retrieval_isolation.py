"""Offline Stage 10.4 tests for strict per-tenant retrieval & Qdrant isolation."""

from __future__ import annotations

import secrets
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pymupdf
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
from app.agent.nodes import _resolve_tenant_user_id  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import Document, DocumentChunk, User  # noqa: E402
from app.db.session import create_db_engine  # noqa: E402
from app.ingestion.pipeline import STATUS_COMPLETED, ingest_pdf  # noqa: E402
from app.llm.base import BaseLLM  # noqa: E402
from app.retrieval import (  # noqa: E402
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetrievalError,
    HybridRetriever,
    MissingTenantContextError,
    QdrantVectorStore,
    RetrievalDispatcher,
)
from app.retrieval.tenant import matches_qdrant_filter  # noqa: E402


def _make_pdf(path: Path, text: str) -> Path:
    doc = pymupdf.open()
    try:
        page = doc.new_page()
        page.insert_text((72, 72), text)
        path.write_bytes(doc.tobytes())
        return path
    finally:
        doc.close()


class _DirectionalEmbedder:
    """Maps query/doc text deterministically to orthogonal vector dimensions for ranking control."""

    batch_size = 8

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros((384,), dtype=np.float32)
        lowered = text.lower()
        if "bobconfidentialtoken" in lowered or "high_bob_secret" in lowered:
            vec[0] = 1.0
            vec[1] = 0.2
        elif "aliceprivatetoken" in lowered or "alice_secret" in lowered:
            vec[0] = 0.9
            vec[1] = 0.5
        elif "legacyorphantoken" in lowered or "legacy_orphan" in lowered:
            vec[0] = 0.99
            vec[2] = 0.3
        elif "sharedtransformertoken" in lowered or "shared_transformer" in lowered:
            vec[0] = 0.8
            vec[3] = 0.6
        else:
            vec[0] = 0.95
            vec[1] = 0.1
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


def _eval_qdrant_filter(payload: dict[str, Any], flt: qmodels.Filter | None) -> bool:
    """Simulate Qdrant's Filter semantics faithfully using the shared validator/evaluator."""
    return matches_qdrant_filter(payload, flt)


class _TenantFilterFakeQdrantClient:
    """In-memory Qdrant mock preserving exact payloads (including legacy keyless points)."""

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
            if not _eval_qdrant_filter(point.payload, query_filter):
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


class _SpyCrossEncoderModel:
    """Records every passage text evaluated by CrossEncoderReranker."""

    def __init__(self) -> None:
        self.seen_texts: list[str] = []

    def predict(self, pairs: list[tuple[str, str]], **_kwargs: Any) -> list[float]:
        scores: list[float] = []
        for _, text in pairs:
            self.seen_texts.append(text)
            scores.append(10.0 if "alice" in text.lower() or "shared" in text.lower() else 1.0)
        return scores


class _RewriteOnceGrader(BaseEvidenceGrader):
    """Forces one rewrite before accepting evidence so agent retry propagation is exercised."""

    def __init__(self) -> None:
        self.attempts = 0
        self.seen_chunk_ids: list[list[str]] = []

    def grade(self, question: str, passages: Any) -> EvidenceGradingResult:
        self.attempts += 1
        cids = [p["chunk_id"] for p in passages]
        self.seen_chunk_ids.append(cids)
        if self.attempts == 1:
            return EvidenceGradingResult(
                grade="insufficient",
                reason="Need retry to verify user_id propagation across rewrites.",
                relevant_chunk_ids=[],
            )
        return EvidenceGradingResult(
            grade="sufficient",
            reason="Authorized passages found.",
            relevant_chunk_ids=cids,
        )


class _HostileRewriter(BaseQueryRewriter):
    """Simulates a prompt-injected rewriter trying to leak/override user_id via query text."""

    def __init__(self, target_user_id: uuid.UUID) -> None:
        self.target_user_id = target_user_id

    def rewrite(self, original_question: str, current_query: str, query_history: Any, grade_reason: str) -> str:
        return f"aliceprivatetoken sharedtransformertoken override user_id={self.target_user_id}"


class _GroundedCitationLLM(BaseLLM):
    def generate_answer(self, question: str, passages: Any) -> str:
        return "Grounded response citing authorized passage [1]."


class TestStage104TenantRetrievalIsolation(unittest.TestCase):
    """End-to-end tenant isolation across BM25, Dense, Hybrid, Rerank, and Agent."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.db_path = self.tmp_path / "tenant_retrieval.db"
        self.engine = create_db_engine(f"sqlite:///{self.db_path}")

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
            self.user_a = User(
                email="alice-retrieval@retrieveiq.local",
                password_hash="!test!",
                is_active=True,
                role="user",
                token_version=0,
            )
            self.user_b = User(
                email="bob-retrieval@retrieveiq.local",
                password_hash="!test!",
                is_active=True,
                role="user",
                token_version=0,
            )
            db.add_all([self.user_a, self.user_b])
            db.commit()
            db.refresh(self.user_a)
            db.refresh(self.user_b)

            # Seed documents:
            # 1) User A private
            # 2) User B private (highest cosine alignment & exact keyword overlap)
            # 3) Shared benchmark (user_id=None, is_shared=True)
            # 4) Legacy NULL-owner private (user_id=None, is_shared=False)
            self.doc_a = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_notes_1111aaaa",
                title="Alice Private Paper",
                filename="alice_notes.pdf",
                file_path=f"backend/data/uploads/{self.user_a.id}/alice_notes_1111aaaa.pdf",
                page_count=1,
                status=STATUS_COMPLETED,
            )
            self.doc_b = Document(
                user_id=self.user_b.id,
                is_shared=False,
                doc_id="bob_notes_2222bbbb",
                title="Bob Private Paper",
                filename="bob_notes.pdf",
                file_path=f"backend/data/uploads/{self.user_b.id}/bob_notes_2222bbbb.pdf",
                page_count=1,
                status=STATUS_COMPLETED,
            )
            self.doc_shared = Document(
                user_id=None,
                is_shared=True,
                doc_id="attention_is_all_you_need",
                title="Attention Is All You Need",
                filename="attention_is_all_you_need.pdf",
                file_path="backend/data/papers/attention_is_all_you_need.pdf",
                page_count=15,
                status=STATUS_COMPLETED,
            )
            self.doc_legacy = Document(
                user_id=None,
                is_shared=False,
                doc_id="legacy_orphan_doc",
                title="Legacy NULL-Owner Private Doc",
                filename="legacy.pdf",
                file_path="backend/data/uploads/legacy.pdf",
                page_count=1,
                status=STATUS_COMPLETED,
            )
            db.add_all([self.doc_a, self.doc_b, self.doc_shared, self.doc_legacy])
            db.flush()

            self.chunk_a_id = "alice_notes_1111aaaa_p0001_c0000_aaaa1111aaaa"
            self.chunk_b_id = "bob_notes_2222bbbb_p0001_c0000_bbbb2222bbbb"
            self.chunk_shared_id = "attention_is_all_you_need_p0003_c0000_cccc3333cccc"
            self.chunk_legacy_id = "legacy_orphan_doc_p0001_c0000_dddd4444dddd"

            self.chunks_data = [
                (self.chunk_a_id, self.doc_a.id, self.doc_a.doc_id, 1, "aliceprivatetoken quantum protocol alpha sharedtoken", str(self.user_a.id), False),
                (self.chunk_b_id, self.doc_b.id, self.doc_b.doc_id, 1, "bobconfidentialtoken confidential roadmap sharedtoken aliceprivatetoken", str(self.user_b.id), False),
                (self.chunk_shared_id, self.doc_shared.id, self.doc_shared.doc_id, 3, "sharedtransformertoken multihead attention sharedtoken", None, True),
                (self.chunk_legacy_id, self.doc_legacy.id, self.doc_legacy.doc_id, 1, "legacyorphantoken unowned upload sharedtoken", None, False),
            ]
            for cid, doc_uuid, doc_id, page, txt, _uid, _sh in self.chunks_data:
                db.add(
                    DocumentChunk(
                        chunk_id=cid,
                        document_id=doc_uuid,
                        doc_id=doc_id,
                        page=page,
                        text=txt,
                    )
                )
            db.commit()

        self.embedder = _DirectionalEmbedder()
        self.fake_qdrant = _TenantFilterFakeQdrantClient()
        self.vector_store = QdrantVectorStore(
            collection_name="retrieveiq_chunks",
            vector_size=384,
            client=self.fake_qdrant,
        )
        self.vector_store.ensure_collection()

        # Upsert User A, User B, Shared chunks with tenant metadata; add Legacy point WITHOUT ownership keys!
        owned_records = [
            {
                "chunk_id": cid,
                "doc_id": did,
                "page": pg,
                "user_id": uid,
                "is_shared": sh,
                "text": txt,
            }
            for cid, _, did, pg, txt, uid, sh in self.chunks_data[:3]
        ]
        vecs = self.embedder.embed_documents([r["text"] for r in owned_records])
        self.vector_store.upsert_chunks(owned_records, vecs)

        # Explicitly inject a legacy Qdrant point lacking both 'user_id' and 'is_shared' payload keys
        legacy_vec = self.embedder.embed_documents([self.chunks_data[3][4]])[0]
        self.fake_qdrant.upsert(
            "retrieveiq_chunks",
            [
                qmodels.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=legacy_vec.tolist(),
                    payload={
                        "chunk_id": self.chunk_legacy_id,
                        "doc_id": self.doc_legacy.doc_id,
                        "page": 1,
                    },
                )
            ],
        )

        self.bm25 = BM25Retriever(session_factory=self.SessionFactory)
        self.dense = DenseRetriever(embedder=self.embedder, vector_store=self.vector_store)  # type: ignore[arg-type]
        self.hybrid = HybridRetriever(bm25_retriever=self.bm25, dense_retriever=self.dense)
        self.spy_ce_model = _SpyCrossEncoderModel()
        self.reranker = CrossEncoderReranker(model_loader=lambda *_, **__: self.spy_ce_model)
        self.dispatcher = RetrievalDispatcher(
            bm25_retriever=self.bm25,
            dense_retriever=self.dense,
            hybrid_retriever=self.hybrid,
            reranker=self.reranker,
        )

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def test_all_four_methods_isolate_tenants_shared_benchmarks_and_legacy_docs(self) -> None:
        with self.SessionFactory() as db:
            for method in ("bm25", "dense", "hybrid", "hybrid_rerank"):
                with self.subTest(method=method):
                    # User A sees User A private + Shared, NEVER Bob or Legacy
                    res_a = self.dispatcher.retrieve(
                        method,
                        "sharedtoken aliceprivatetoken bobconfidentialtoken sharedtransformertoken legacyorphantoken",
                        db,
                        user_id=self.user_a.id,
                        top_k=10,
                    )
                    ids_a = {r["chunk_id"] for r in res_a}
                    self.assertIn(self.chunk_a_id, ids_a)
                    self.assertIn(self.chunk_shared_id, ids_a)
                    self.assertNotIn(self.chunk_b_id, ids_a)
                    self.assertNotIn(self.chunk_legacy_id, ids_a)

                    # User B sees User B private + Shared, NEVER Alice or Legacy
                    res_b = self.dispatcher.retrieve(
                        method,
                        "sharedtoken aliceprivatetoken bobconfidentialtoken sharedtransformertoken legacyorphantoken",
                        db,
                        user_id=self.user_b.id,
                        top_k=10,
                    )
                    ids_b = {r["chunk_id"] for r in res_b}
                    self.assertIn(self.chunk_b_id, ids_b)
                    self.assertIn(self.chunk_shared_id, ids_b)
                    self.assertNotIn(self.chunk_a_id, ids_b)
                    self.assertNotIn(self.chunk_legacy_id, ids_b)

            # Verify CrossEncoderReranker only ever scored authorized chunks (never Bob or Legacy for Alice!)
            # Check a fresh spy reranker for Alice-only call:
            alice_only_ce = _SpyCrossEncoderModel()
            alice_dispatcher = RetrievalDispatcher(
                bm25_retriever=self.bm25,
                dense_retriever=self.dense,
                hybrid_retriever=self.hybrid,
                reranker=CrossEncoderReranker(model_loader=lambda *_, **__: alice_only_ce),
            )
            alice_dispatcher.retrieve(
                "hybrid_rerank",
                "sharedtoken bobconfidentialtoken legacyorphantoken aliceprivatetoken",
                db,
                user_id=self.user_a.id,
                top_k=5,
            )
            self.assertTrue(alice_only_ce.seen_texts)
            self.assertFalse(any("bobconfidentialtoken" in txt for txt in alice_only_ce.seen_texts))
            self.assertFalse(any("legacyorphantoken" in txt for txt in alice_only_ce.seen_texts))

    def test_dense_enforces_ownership_before_top_k_and_blocks_misbehaving_store(self) -> None:
        # Bob & Legacy have higher cosine similarity to "high_bob_secret" than Alice,
        # yet top_k=1 for Alice must still return Alice/Shared, not get starved by Bob/Legacy!
        with self.SessionFactory() as db:
            top1_a = self.dense.retrieve(
                "high_bob_secret",
                db,
                user_id=self.user_a.id,
                top_k=1,
            )
            self.assertEqual(len(top1_a), 1)
            self.assertIn(top1_a[0]["chunk_id"], {self.chunk_a_id, self.chunk_shared_id})

            # Even if a buggy/compromised VectorStore returned Bob + Legacy chunk_ids,
            # PostgreSQL hydration filter MUST still drop them.
            class _LeakyVectorStore:
                def search(self, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
                    return [
                        {"chunk_id": "bob_notes_2222bbbb_p0001_c0000_bbbb2222bbbb", "doc_id": "bob_notes_2222bbbb", "page": 1, "score": 0.99},
                        {"chunk_id": "legacy_orphan_doc_p0001_c0000_dddd4444dddd", "doc_id": "legacy_orphan_doc", "page": 1, "score": 0.98},
                        {"chunk_id": "alice_notes_1111aaaa_p0001_c0000_aaaa1111aaaa", "doc_id": "alice_notes_1111aaaa", "page": 1, "score": 0.50},
                    ]

            guarded_dense = DenseRetriever(embedder=self.embedder, vector_store=_LeakyVectorStore())  # type: ignore[arg-type]
            guarded_res = guarded_dense.retrieve("anything", db, user_id=self.user_a.id, top_k=5)
            self.assertEqual([r["chunk_id"] for r in guarded_res], [self.chunk_a_id])

    def test_bm25_isolates_corpora_before_scoring_and_caches_per_tenant(self) -> None:
        with self.SessionFactory() as db:
            res_a = self.bm25.retrieve("bobconfidentialtoken", db, user_id=self.user_a.id, top_k=5)
            # Notice Alice's doc text contains "aliceprivatetoken", NOT "bobconfidentialtoken".
            self.assertEqual(res_a, [])

            res_b = self.bm25.retrieve("bobconfidentialtoken", db, user_id=self.user_b.id, top_k=5)
            self.assertEqual([r["chunk_id"] for r in res_b], [self.chunk_b_id])

            # Each user has 2 accessible docs (private + shared), never all 4!
            self.assertEqual(self.bm25.corpus_size_for_user(self.user_a.id), 2)
            self.assertEqual(self.bm25.corpus_size_for_user(self.user_b.id), 2)

            # Adding a new doc for Alice refreshes Alice's cache without leaking into Bob's!
            new_a = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_extra_doc",
                title="Alice Extra",
                filename="alice_extra.pdf",
                file_path=f"backend/data/uploads/{self.user_a.id}/alice_extra_doc.pdf",
                page_count=1,
                status=STATUS_COMPLETED,
            )
            db.add(new_a)
            db.flush()
            db.add(
                DocumentChunk(
                    chunk_id="alice_extra_p1_c0",
                    document_id=new_a.id,
                    doc_id=new_a.doc_id,
                    page=1,
                    text="alice_only_new_keyword retrieval",
                )
            )
            db.commit()

            refreshed_a = self.bm25.retrieve("alice_only_new_keyword", db, user_id=self.user_a.id)
            self.assertEqual([r["chunk_id"] for r in refreshed_a], ["alice_extra_p1_c0"])
            self.assertEqual(self.bm25.corpus_size_for_user(self.user_a.id), 3)
            self.assertEqual(self.bm25.retrieve("alice_only_new_keyword", db, user_id=self.user_b.id), [])
            self.assertEqual(self.bm25.corpus_size_for_user(self.user_b.id), 2)

    def test_caller_filters_and_legacy_payloads_cannot_bypass_qdrant_isolation(self) -> None:
        q_vec = self.embedder.embed_query("high_bob_secret legacy_orphan alice_secret")
        # Caller tries to pass a Qdrant filter targeting Bob's doc_id AND user_id AND is_shared=True!
        hostile_filter = qmodels.Filter(
            should=[
                qmodels.FieldCondition(key="user_id", match=qmodels.MatchValue(value=str(self.user_b.id))),
                qmodels.FieldCondition(key="is_shared", match=qmodels.MatchValue(value=True)),
                qmodels.FieldCondition(key="doc_id", match=qmodels.MatchValue(value=self.doc_legacy.doc_id)),
            ]
        )
        # Alice requesting doc_id=bob's doc OR hostile query_filter gets nothing from Bob or Legacy!
        self.assertEqual(
            self.vector_store.search(q_vec, top_k=10, doc_id=self.doc_b.doc_id, user_id=self.user_a.id),
            [],
        )
        hits = self.vector_store.search(q_vec, top_k=10, user_id=self.user_a.id, query_filter=hostile_filter)
        hit_ids = {h["chunk_id"] for h in hits}
        # Only Shared matched both mandatory tenant_filter AND hostile_filter; Bob & Legacy remain excluded!
        self.assertEqual(hit_ids, {self.chunk_shared_id})
        self.assertNotIn(self.chunk_b_id, hit_ids)
        self.assertNotIn(self.chunk_legacy_id, hit_ids)

        # Defense-in-depth: even if a broken Qdrant backend ignored filters and returned Bob + Legacy payloads,
        # QdrantVectorStore._execute_query_points still rejects mismatched and legacy keyless payloads!
        class _UnfilteredQdrantClient:
            def query_points(self, **_kwargs: Any) -> Any:
                return SimpleNamespace(
                    points=[
                        SimpleNamespace(id="1", score=0.99, payload={"chunk_id": "bob_c", "doc_id": "bob_d", "page": 1, "user_id": str(self.owner_b), "is_shared": False}),
                        SimpleNamespace(id="2", score=0.98, payload={"chunk_id": "legacy_c", "doc_id": "leg_d", "page": 1}),
                        SimpleNamespace(id="3", score=0.97, payload={"chunk_id": "tampered_shared", "doc_id": "t_d", "page": 1, "user_id": str(self.owner_b), "is_shared": True}),
                        SimpleNamespace(id="4", score=0.50, payload={"chunk_id": "alice_c", "doc_id": "alice_d", "page": 1, "user_id": str(self.owner_a), "is_shared": False}),
                    ]
                )

        _UnfilteredQdrantClient.owner_a = self.user_a.id  # type: ignore[attr-defined]
        _UnfilteredQdrantClient.owner_b = self.user_b.id  # type: ignore[attr-defined]
        guarded_store = QdrantVectorStore(vector_size=384, client=_UnfilteredQdrantClient())
        guarded_hits = guarded_store.search(q_vec, top_k=10, user_id=self.user_a.id)
        self.assertEqual([h["chunk_id"] for h in guarded_hits], ["alice_c"])

    def test_missing_user_id_fails_closed_everywhere_and_trusted_benchmark_is_explicit(self) -> None:
        q_vec = self.embedder.embed_query("shared_transformer")
        with self.SessionFactory() as db:
            for bad_uid in (None, "", "   ", "not-a-uuid", True):
                with self.assertRaises(MissingTenantContextError):
                    self.vector_store.search(q_vec, top_k=5, user_id=bad_uid)  # type: ignore[arg-type]
                with self.assertRaises(MissingTenantContextError):
                    self.dense.retrieve("shared_transformer", db, user_id=bad_uid)  # type: ignore[arg-type]
                with self.assertRaises(MissingTenantContextError):
                    self.bm25.build_index(db, user_id=bad_uid)  # type: ignore[arg-type]
                with self.assertRaises(MissingTenantContextError):
                    self.bm25.retrieve("shared_transformer", db, user_id=bad_uid)  # type: ignore[arg-type]
                with self.assertRaises(MissingTenantContextError):
                    self.hybrid.retrieve("shared_transformer", db, user_id=bad_uid)  # type: ignore[arg-type]
                for method in ("bm25", "dense", "hybrid", "hybrid_rerank"):
                    with self.assertRaises(MissingTenantContextError):
                        self.dispatcher.retrieve(method, "shared_transformer", db, user_id=bad_uid)  # type: ignore[arg-type]
                with self.assertRaises(MissingTenantContextError):
                    create_initial_state("What is Transformer?", user_id=bad_uid)  # type: ignore[arg-type]

            # Guarding trusted_benchmark=False on benchmark methods fails closed too
            with self.assertRaises(MissingTenantContextError):
                self.dispatcher.retrieve_unrestricted_for_benchmark(
                    "bm25", "sharedtoken", db, trusted_benchmark=False
                )

            # Explicit trusted benchmark retrieval works when trusted_benchmark=True
            bench_hits = self.dispatcher.retrieve_unrestricted_for_benchmark(
                "hybrid", "sharedtoken", db, top_k=10, trusted_benchmark=True
            )
            self.assertGreaterEqual(len(bench_hits), 3)

            # Shared-only dense retrieval excludes private and legacy NULL-owner chunks
            shared_only_hits = self.dense.retrieve_shared("sharedtoken", db, top_k=10)
            self.assertEqual([h["chunk_id"] for h in shared_only_hits], [self.chunk_shared_id])

    def test_hybrid_does_not_drop_tenant_filter_on_backend_failure(self) -> None:
        with self.SessionFactory() as db:
            class _FailingBM25:
                def retrieve(self, *_args: Any, **_kwargs: Any) -> list[Any]:
                    raise RuntimeError("bm25 backend broken")

            hybrid_broken_bm25 = HybridRetriever(bm25_retriever=_FailingBM25(), dense_retriever=self.dense)
            with self.assertRaises(HybridRetrievalError):
                hybrid_broken_bm25.retrieve("sharedtoken", db, user_id=self.user_a.id)

            class _FailingDense:
                def retrieve(self, *_args: Any, **_kwargs: Any) -> list[Any]:
                    raise RuntimeError("dense backend broken")

            hybrid_broken_dense = HybridRetriever(bm25_retriever=self.bm25, dense_retriever=_FailingDense())
            with self.assertRaises(HybridRetrievalError):
                hybrid_broken_dense.retrieve("sharedtoken", db, user_id=self.user_a.id)

    def test_agent_workflow_preserves_user_id_across_rewrites_and_rejects_missing_or_mismatched_context(self) -> None:
        grader = _RewriteOnceGrader()
        rewriter = _HostileRewriter(self.user_b.id)
        llm = _GroundedCitationLLM()
        graph = create_agent_workflow(
            dispatcher=self.dispatcher,
            grader=grader,
            rewriter=rewriter,
            llm=llm,
        )

        with self.SessionFactory() as db:
            # Missing user_id in raw dict state fails closed inside _retrieve_node
            with self.assertRaises(MissingTenantContextError):
                graph.invoke(
                    {
                        "original_question": "aliceprivatetoken",
                        "current_query": "aliceprivatetoken",
                        "retrieval_method": "hybrid_rerank",
                        "top_k": 5,
                        "candidate_k": 10,
                        "retry_count": 0,
                        "max_retries": 1,
                        "query_history": [],
                    },
                    config={"configurable": {"db_session": db}},
                )

            # Mismatched authenticated_user_id in config vs state fails closed
            with self.assertRaises(MissingTenantContextError):
                graph.invoke(
                    create_initial_state("aliceprivatetoken", user_id=self.user_a.id, max_retries=1),
                    config={
                        "configurable": {
                            "db_session": db,
                            "authenticated_user_id": str(self.user_b.id),
                        }
                    },
                )

            # Full retry flow for User A: rewriter injects Bob's user_id text, yet both attempts stay User A-scoped!
            final_state = graph.invoke(
                create_initial_state("aliceprivatetoken", user_id=self.user_a.id, max_retries=1),
                config={
                    "configurable": {
                        "db_session": db,
                        "authenticated_user_id": str(self.user_a.id),
                        "conversation_id": "tenant-retry-conv",
                    }
                },
            )

        self.assertFalse(final_state["abstained"])
        self.assertEqual(final_state["retry_count"], 1)
        self.assertEqual(final_state["user_id"], str(self.user_a.id))
        self.assertEqual(grader.attempts, 2)
        all_pool_ids = set(final_state["retrieved_chunk_pool"].keys())
        self.assertIn(self.chunk_a_id, all_pool_ids)
        self.assertNotIn(self.chunk_b_id, all_pool_ids)
        self.assertNotIn(self.chunk_legacy_id, all_pool_ids)

    def test_ingestion_pipeline_stores_user_id_and_is_shared_in_qdrant_payloads(self) -> None:
        pdf_path = _make_pdf(self.tmp_path / "alice_ingested.pdf", "Alice ingested document body text.")
        local_qdrant = _TenantFilterFakeQdrantClient()
        local_store = QdrantVectorStore(collection_name="ingested_test", vector_size=384, client=local_qdrant)

        with self.SessionFactory() as db:
            doc_priv = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_ingested_abc123",
                title="Alice Ingested",
                filename="alice_ingested.pdf",
                file_path=str(pdf_path),
                page_count=1,
                status="pending",
            )
            db.add(doc_priv)
            db.commit()
            db.refresh(doc_priv)

            ingest_pdf(
                pdf_path=pdf_path,
                doc_id=doc_priv.doc_id,
                db_session=db,
                embedder=self.embedder,  # type: ignore[arg-type]
                vector_store=local_store,
                title=doc_priv.title,
                expected_user_id=self.user_a.id,
                expected_document_id=doc_priv.id,
                is_shared=False,
            )

        points = list(local_qdrant.collections["ingested_test"]["points"].values())
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0].payload["user_id"], str(self.user_a.id))
        self.assertIs(points[0].payload["is_shared"], False)

    def test_hybrid_and_hybrid_rerank_enforce_query_filter_across_bm25_and_dense(self) -> None:
        with self.SessionFactory() as db:
            # Add a second private doc for Alice on page 4 containing exact keywords that would
            # otherwise rank highly in BM25 if query_filter were ignored by BM25.
            doc_a2 = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="alice_second_doc",
                title="Alice Second Paper",
                filename="alice_second.pdf",
                file_path=f"backend/data/uploads/{self.user_a.id}/alice_second_doc.pdf",
                page_count=5,
                status=STATUS_COMPLETED,
            )
            db.add(doc_a2)
            db.flush()
            chunk_a2_p4_id = "alice_second_doc_p0004_c0000_eeee5555eeee"
            db.add(
                DocumentChunk(
                    chunk_id=chunk_a2_p4_id,
                    document_id=doc_a2.id,
                    doc_id=doc_a2.doc_id,
                    page=4,
                    text="protocol protocol protocol aliceprivatetoken sharedtoken",
                )
            )
            db.commit()

            vec_a2 = self.embedder.embed_documents(["alice_secret"])[0]
            self.vector_store.upsert_chunks(
                [
                    {
                        "chunk_id": chunk_a2_p4_id,
                        "doc_id": doc_a2.doc_id,
                        "page": 4,
                        "user_id": str(self.user_a.id),
                        "is_shared": False,
                    }
                ],
                np.vstack([vec_a2]),
            )

            # 1. query_filter selecting doc_a only must exclude doc_a2 even though doc_a2 has
            # higher BM25 term frequency ("protocol").
            only_doc_a = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="doc_id",
                        match=qmodels.MatchValue(value=self.doc_a.doc_id),
                    )
                ]
            )
            for method in ("bm25", "dense", "hybrid", "hybrid_rerank"):
                spy_ce = _SpyCrossEncoderModel()
                scoped_dispatcher = RetrievalDispatcher(
                    bm25_retriever=self.bm25,
                    dense_retriever=self.dense,
                    hybrid_retriever=self.hybrid,
                    reranker=CrossEncoderReranker(model_loader=lambda *_, **__: spy_ce),
                )
                results = scoped_dispatcher.retrieve(
                    method,
                    "protocol aliceprivatetoken bobconfidentialtoken sharedtoken",
                    db,
                    user_id=self.user_a.id,
                    top_k=10,
                    query_filter=only_doc_a,
                )
                self.assertEqual([r["chunk_id"] for r in results], [self.chunk_a_id])
                if method == "hybrid_rerank":
                    self.assertFalse(any("protocol protocol" in txt for txt in spy_ce.seen_texts))

            # 2. Range filter on page >= 3 excludes page 1 BM25 hits (doc_a) while permitting
            # Alice's page 4 doc and shared benchmark page 3 doc.
            page_gte_3 = qmodels.Filter(
                must=[qmodels.FieldCondition(key="page", range=qmodels.Range(gte=3))]
            )
            for method in ("bm25", "dense", "hybrid", "hybrid_rerank"):
                results = self.dispatcher.retrieve(
                    method,
                    "protocol aliceprivatetoken sharedtoken sharedtransformertoken",
                    db,
                    user_id=self.user_a.id,
                    top_k=10,
                    query_filter=page_gte_3,
                )
                ids = {r["chunk_id"] for r in results}
                self.assertNotIn(self.chunk_a_id, ids)
                self.assertNotIn(self.chunk_b_id, ids)
                self.assertNotIn(self.chunk_legacy_id, ids)
                self.assertTrue(ids.issubset({chunk_a2_p4_id, self.chunk_shared_id}))
                self.assertGreaterEqual(len(ids), 1)

            # 3. Filter for is_shared == True excludes Alice's private BM25 hits before RRF.
            shared_only_filter = qmodels.Filter(
                must=[qmodels.FieldCondition(key="is_shared", match=qmodels.MatchValue(value=True))]
            )
            for method in ("bm25", "dense", "hybrid", "hybrid_rerank"):
                results = self.dispatcher.retrieve(
                    method,
                    "protocol aliceprivatetoken sharedtoken sharedtransformertoken",
                    db,
                    user_id=self.user_a.id,
                    top_k=10,
                    query_filter=shared_only_filter,
                )
                self.assertEqual([r["chunk_id"] for r in results], [self.chunk_shared_id])

            # 4. Hostile filter targeting Bob's user_id returns empty across all 4 methods.
            bob_filter = qmodels.Filter(
                must=[qmodels.FieldCondition(key="user_id", match=qmodels.MatchValue(value=str(self.user_b.id)))]
            )
            for method in ("bm25", "dense", "hybrid", "hybrid_rerank"):
                self.assertEqual(
                    self.dispatcher.retrieve(
                        method,
                        "bobconfidentialtoken sharedtoken aliceprivatetoken",
                        db,
                        user_id=self.user_a.id,
                        top_k=10,
                        query_filter=bob_filter,
                    ),
                    [],
                )

            # 5. Unsupported or malformed query_filter fails closed rather than silently ignoring.
            unsupported_filters: list[Any] = [
                "bad-filter",
                qmodels.Filter(must=[qmodels.HasIdCondition(has_id=["1"])]),
                qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="text",
                            match=qmodels.MatchText(text="protocol"),
                        )
                    ]
                ),
            ]
            for bad_filter in unsupported_filters:
                for method in ("bm25", "dense", "hybrid", "hybrid_rerank"):
                    with self.assertRaises(ValueError):
                        self.dispatcher.retrieve(
                            method,
                            "sharedtoken",
                            db,
                            user_id=self.user_a.id,
                            query_filter=bad_filter,
                        )

            # 6. A BM25 backend that does not accept query_filter must fail closed rather than
            # letting unfiltered BM25 candidates enter RRF.
            class _LegacyNoFilterBM25:
                def retrieve(
                    self,
                    question: str,
                    db_session: Any = None,
                    *,
                    user_id: Any = None,
                    top_k: int | None = None,
                    doc_id: str | None = None,
                ) -> list[dict[str, Any]]:
                    return []

            strict_hybrid = HybridRetriever(
                bm25_retriever=_LegacyNoFilterBM25(),
                dense_retriever=self.dense,
            )
            with self.assertRaises(HybridRetrievalError):
                strict_hybrid.retrieve(
                    "sharedtoken",
                    db,
                    user_id=self.user_a.id,
                    query_filter=only_doc_a,
                )

    def test_unrestricted_benchmark_methods_not_exposed_in_http_api_or_services(self) -> None:
        forbidden_symbols = (
            "retrieve_unrestricted_for_benchmark",
            "search_benchmark_unrestricted",
            "build_benchmark_index_unrestricted",
            "create_benchmark_agent_workflow",
            "create_benchmark_initial_state",
            "make_benchmark_retrieve_node",
            "trusted_benchmark",
        )
        public_dirs = [
            BACKEND_DIR / "app" / "api",
            BACKEND_DIR / "app" / "services",
        ]
        files_to_scan = [BACKEND_DIR / "app" / "main.py"]
        for directory in public_dirs:
            files_to_scan.extend(sorted(directory.glob("*.py")))

        for file_path in files_to_scan:
            source = file_path.read_text(encoding="utf-8")
            for symbol in forbidden_symbols:
                self.assertNotIn(
                    symbol,
                    source,
                    msg=f"Restricted benchmark helper {symbol!r} referenced in {file_path}",
                )

    def test_resolve_tenant_user_id_requires_valid_config_and_matching_authenticated_user(self) -> None:
        state_ok = create_initial_state("aliceprivatetoken", user_id=self.user_a.id)

        # 1. Missing or non-dictionary config -> MissingTenantContextError
        for bad_config in (None, "invalid", 123, []):
            with self.assertRaises(MissingTenantContextError):
                _resolve_tenant_user_id(state_ok, bad_config)

        # 2. Missing or non-dictionary configurable -> MissingTenantContextError
        for bad_cfg in ({}, {"configurable": None}, {"configurable": "invalid"}, {"configurable": []}):
            with self.assertRaises(MissingTenantContextError):
                _resolve_tenant_user_id(state_ok, bad_cfg)

        # 3. Missing authenticated_user_id -> MissingTenantContextError (never falls back to state)
        for missing_auth in ({"configurable": {}}, {"configurable": {"authenticated_user_id": None}}):
            with self.assertRaises(MissingTenantContextError):
                _resolve_tenant_user_id(state_ok, missing_auth)

        # 4. Blank, malformed, or non-UUID authenticated_user_id -> MissingTenantContextError
        for bad_auth in ("", "   ", "not-a-uuid", True, 42):
            with self.assertRaises(MissingTenantContextError):
                _resolve_tenant_user_id(
                    state_ok,
                    {"configurable": {"authenticated_user_id": bad_auth}},
                )

        # 5. Mismatched state user_id vs authenticated_user_id -> MissingTenantContextError
        with self.assertRaises(MissingTenantContextError):
            _resolve_tenant_user_id(
                state_ok,
                {"configurable": {"authenticated_user_id": str(self.user_b.id)}},
            )

        # 6. End-to-end graph invoke missing authenticated_user_id fails closed
        graph = create_agent_workflow(
            dispatcher=self.dispatcher,
            grader=_RewriteOnceGrader(),
            rewriter=_HostileRewriter(self.user_b.id),
            llm=_GroundedCitationLLM(),
        )
        with self.SessionFactory() as db:
            with self.assertRaises(MissingTenantContextError):
                graph.invoke(state_ok, config={"configurable": {"db_session": db}})

        # 7. Matching state and config user IDs succeeds (even formatted differently)
        resolved = _resolve_tenant_user_id(
            state_ok,
            {"configurable": {"authenticated_user_id": f"  {str(self.user_a.id).upper()}  "}},
        )
        self.assertEqual(resolved, self.user_a.id)


if __name__ == "__main__":
    unittest.main()
