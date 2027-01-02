"""Offline Stage 11.4.2 tests for multi-document comparison schemas, service, and API."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import event
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.analysis import (  # noqa: E402
    BaseClaimExtractor,
    BaseContradictionDetector,
    ClaimConfigurationError,
    ClaimExtractionError,
    ClaimExtractionResult,
    ContradictionAnalysisResult,
    ContradictionConfigurationError,
    ContradictionDetectionError,
    ContradictionFinding,
    ExtractedClaim,
    GeminiClaimExtractor,
    GeminiContradictionDetector,
    prefilter_candidate_pairs,
)
from app.api.dependencies import (  # noqa: E402
    get_citation_verifier,
    get_claim_extractor,
    get_contradiction_detector,
    get_retrieval_dispatcher,
)
from app.api.schemas import (  # noqa: E402
    DocumentCompareRequest,
    DocumentCompareResponse,
    HTTPValidationErrorResponse,
)
from app.auth import create_access_token, hash_password  # noqa: E402
from app.citations import CitationVerifier  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import Document, DocumentChunk, User  # noqa: E402
from app.db.session import create_db_engine, get_db  # noqa: E402
from app.ingestion.pipeline import (  # noqa: E402
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_PROCESSING,
)
from app.llm.base import LLMConfigurationError, LLMError  # noqa: E402
from app.main import create_app  # noqa: E402
from app.retrieval import (  # noqa: E402
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
    MAX_CANDIDATE_K,
    MAX_TOTAL_PASSAGES,
    QdrantVectorStore,
    RetrievalDispatcher,
    RetrievalDispatcherError,
)
from app.services.comparisons import (  # noqa: E402
    ComparisonBackendError,
    ComparisonConfigurationError,
    ComparisonNotFoundError,
    ComparisonProviderError,
    ComparisonProviderTemporaryError,
    ComparisonValidationError,
    compare_documents,
)
from app.services.conversations import (  # noqa: E402
    GUEST_USER_EMAIL,
    GUEST_USER_PASSWORD_HASH,
)


class _KeywordEmbedder:
    batch_size = 8

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros((384,), dtype=np.float32)
        lowered = text.lower()
        if "alpha" in lowered or "squad" in lowered:
            vec[0] += 1.0
        if "beta" in lowered:
            vec[1] += 1.0
        if "gamma" in lowered or "shared" in lowered:
            vec[2] += 1.0
        if "secret" in lowered or "bob" in lowered:
            vec[3] += 1.0
        if np.linalg.norm(vec) == 0.0:
            vec[4] = 1.0
        return vec / float(np.linalg.norm(vec))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class _DeterministicScorerModel:
    def predict(self, pairs: list[tuple[str, str]], **_: Any) -> np.ndarray:
        scores = []
        for idx, (_q, passage) in enumerate(pairs):
            scores.append(10.0 - idx * 0.1 + (0.5 if "metric" in passage.lower() else 0.0))
        return np.asarray(scores, dtype=np.float32)


class _FakeQdrantClient:
    def __init__(self) -> None:
        self.points: dict[Any, Any] = {}

    def get_collections(self) -> Any:
        return type("_Cols", (), {"collections": []})()

    def create_collection(self, **_kw: Any) -> None:
        return None

    def upsert(self, collection_name: str, points: list[Any], wait: bool = True) -> None:
        for p in points:
            self.points[p.id] = p

    def query_points(
        self,
        *,
        collection_name: str,
        query: list[float],
        limit: int = 10,
        query_filter: Any = None,
        with_payload: bool = True,
        with_vectors: bool = False,
        **_kw: Any,
    ) -> Any:
        from app.retrieval.tenant import matches_qdrant_filter

        q = np.asarray(query, dtype=np.float32)
        scored: list[Any] = []
        for pt in self.points.values():
            payload = dict(pt.payload or {})
            if query_filter is not None and not matches_qdrant_filter(payload, query_filter):
                continue
            vec = np.asarray(pt.vector, dtype=np.float32)
            score = float(np.dot(q, vec))
            scored.append(type("_Hit", (), {"id": pt.id, "score": score, "payload": payload})())
        scored.sort(key=lambda h: h.score, reverse=True)
        return type("_Resp", (), {"points": scored[:limit]})()

    def delete(self, **_kw: Any) -> None:
        return None


def _base_claim_from_passage(
    passage: dict[str, Any],
    *,
    claim_id: str,
    claim_text: str,
    topic: str = "SQuAD F1 performance",
    metric: str | None = "F1",
    dataset: str | None = "SQuAD",
    setting: str | None = "dev split",
    reported_value: str | None = None,
    polarity: str | None = "positive",
) -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=claim_id,
        doc_id=str(passage["doc_id"]),
        document_title=str(passage["document_title"]),
        chunk_id=str(passage["chunk_id"]),
        page=int(passage["page"]),
        claim_text=claim_text,
        topic=topic,
        metric=metric,
        dataset=dataset,
        setting=setting,
        reported_value=reported_value,
        polarity=polarity,  # type: ignore[arg-type]
        evidence_span=None,
        source_excerpt=str(passage["text"]),
    )


class TestStage1142ComparisonAPIAndService(unittest.TestCase):
    """Comprehensive offline tests for Stage 11.4.2 request/response, service, and API."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.tmp_dir.name) / "stage1142_compare.db"
        self.engine = create_db_engine(f"sqlite+pysqlite:///{db_path}")

        @event.listens_for(self.engine, "connect")
        def _fk_on(dbapi_conn: Any, _rec: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self.SessionFactory = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )
        self.settings = Settings(
            _env_file=None,
            app_env="test",
            jwt_secret_key="stage1142-comparison-test-secret-0123456789abcdef",
            gemini_api_key="AIzaDummyUnitTestKey00000000000000",
        )

        self.embedder = _KeywordEmbedder()
        self.qdrant_client = _FakeQdrantClient()
        self.vector_store = QdrantVectorStore(client=self.qdrant_client)

        with self.SessionFactory() as db:
            self.alice = User(
                email="alice@retrieveiq.local",
                password_hash=hash_password("AliceStrongPass123!"),
                is_active=True,
                role="user",
            )
            self.bob = User(
                email="bob@retrieveiq.local",
                password_hash=hash_password("BobStrongPass123!"),
                is_active=True,
                role="user",
            )
            self.guest = User(
                email=GUEST_USER_EMAIL,
                password_hash=GUEST_USER_PASSWORD_HASH,
                is_active=False,
                role="guest",
            )
            db.add_all([self.alice, self.bob, self.guest])
            db.flush()

            doc_specs = [
                (
                    "doc_alpha",
                    self.alice.id,
                    False,
                    "Alpha Model Study",
                    STATUS_COMPLETED,
                    [
                        ("doc_alpha_p0002_c0001", 2, "alpha metric RetrieverX SQuAD F1 reached 88.4 on dev split."),
                    ],
                ),
                (
                    "doc_beta",
                    self.alice.id,
                    False,
                    "Beta Replication Study",
                    STATUS_COMPLETED,
                    [
                        ("doc_beta_p0004_c0001", 4, "beta metric RetrieverX SQuAD F1 dropped to 74.1 on dev split."),
                    ],
                ),
                (
                    "doc_latency",
                    self.alice.id,
                    False,
                    "Latency Natural Questions Study",
                    STATUS_COMPLETED,
                    [
                        ("doc_latency_p0002_c0001", 2, "beta metric RetrieverX latency improved on Natural Questions at 10 ms dev split."),
                    ],
                ),
                (
                    "doc_shared",
                    None,
                    True,
                    "Shared Benchmark Paper",
                    STATUS_COMPLETED,
                    [
                        ("doc_shared_p0001_c0001", 1, "shared metric RetrieverX SQuAD F1 reached 88.4 on dev split."),
                    ],
                ),
                (
                    "doc_alice_extra1",
                    self.alice.id,
                    False,
                    "Extra Study One",
                    STATUS_COMPLETED,
                    [
                        ("doc_alice_extra1_p0001_c0001", 1, "alpha extra1 SQuAD latency 12 ms."),
                    ],
                ),
                (
                    "doc_alice_extra2",
                    self.alice.id,
                    False,
                    "Extra Study Two",
                    STATUS_COMPLETED,
                    [
                        ("doc_alice_extra2_p0001_c0001", 1, "alpha extra2 SQuAD latency 14 ms."),
                    ],
                ),
                (
                    "doc_empty_query_miss",
                    self.alice.id,
                    False,
                    "Unrelated Cooking Notes",
                    STATUS_COMPLETED,
                    [
                        ("doc_empty_p0001_c0001", 1, "zzzz_no_keyword_overlap_xyz123"),
                    ],
                ),
                (
                    "doc_bob_private",
                    self.bob.id,
                    False,
                    "Bob Confidential Paper",
                    STATUS_COMPLETED,
                    [
                        ("doc_bob_p0001_c0001", 1, "bob secret confidential alpha metric SQuAD F1 99.0."),
                    ],
                ),
                (
                    "doc_legacy_unowned",
                    None,
                    False,
                    "Legacy Unowned Paper",
                    STATUS_COMPLETED,
                    [
                        ("doc_legacy_p0001_c0001", 1, "legacy orphan alpha metric SQuAD F1."),
                    ],
                ),
                (
                    "doc_pending",
                    self.alice.id,
                    False,
                    "Pending Ingestion Paper",
                    STATUS_PENDING,
                    [],
                ),
            ]

            qdrant_rows: list[dict[str, Any]] = []
            for did, owner_id, shared, title, status_val, chunks in doc_specs:
                d = Document(
                    user_id=owner_id,
                    is_shared=shared,
                    doc_id=did,
                    title=title,
                    filename=f"{did}.pdf",
                    file_path=f"backend/data/uploads/{did}.pdf",
                    page_count=5,
                    status=status_val,
                )
                db.add(d)
                db.flush()
                for cid, page, txt in chunks:
                    db.add(
                        DocumentChunk(
                            chunk_id=cid,
                            document_id=d.id,
                            doc_id=did,
                            page=page,
                            text=txt,
                        )
                    )
                    qdrant_rows.append(
                        {
                            "chunk_id": cid,
                            "doc_id": did,
                            "page": page,
                            "user_id": str(owner_id) if owner_id is not None else None,
                            "is_shared": shared,
                            "text": txt,
                        }
                    )
            db.commit()

        vecs = self.embedder.embed_documents([r["text"] for r in qdrant_rows])
        self.vector_store.upsert_chunks(qdrant_rows, vecs)

        self.bm25 = BM25Retriever(default_top_k=10, session_factory=self.SessionFactory)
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
            model_loader=lambda *_a, **_kw: _DeterministicScorerModel()
        )
        self.dispatcher = RetrievalDispatcher(
            bm25_retriever=self.bm25,
            dense_retriever=self.dense,
            hybrid_retriever=self.hybrid,
            reranker=self.reranker,
            default_top_k=10,
            default_candidate_k=20,
        )

        self.alice_token, _ = create_access_token(
            user_id=self.alice.id,
            token_version=self.alice.token_version,
            settings=self.settings,
        )
        self.bob_token, _ = create_access_token(
            user_id=self.bob.id,
            token_version=self.bob.token_version,
            settings=self.settings,
        )
        self.guest_token, _ = create_access_token(
            user_id=self.guest.id,
            token_version=self.guest.token_version,
            settings=self.settings,
        )

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _build_client(
        self,
        *,
        claim_extractor: BaseClaimExtractor | None = None,
        contradiction_detector: BaseContradictionDetector | None = None,
        dispatcher: RetrievalDispatcher | Any | None = None,
        verifier: CitationVerifier | None = None,
    ) -> TestClient:
        app = create_app()

        def _override_db():
            db = self.SessionFactory()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_settings] = lambda: self.settings
        app.dependency_overrides[get_retrieval_dispatcher] = (
            lambda: dispatcher or self.dispatcher
        )
        resolved_verifier = verifier or CitationVerifier()
        app.dependency_overrides[get_citation_verifier] = lambda: resolved_verifier
        if claim_extractor is not None:
            app.dependency_overrides[get_claim_extractor] = lambda: claim_extractor
        if contradiction_detector is not None:
            app.dependency_overrides[get_contradiction_detector] = (
                lambda: contradiction_detector
            )
        return TestClient(app)

    def test_request_and_response_schema_validation(self) -> None:
        # 2 and 5 docs accepted
        r2 = DocumentCompareRequest(doc_ids=["doc_alpha", "doc_beta"])
        self.assertEqual(r2.doc_ids, ["doc_alpha", "doc_beta"])
        r5 = DocumentCompareRequest(
            doc_ids=["d1", "d2", "d3", "d4", "d5"],
            focus_topic="  SQuAD comparison  ",
            top_k_per_doc=3,
            candidate_k=50,
            max_total_passages=25,
            max_candidate_pairs=50,
        )
        self.assertEqual(r5.focus_topic, "SQuAD comparison")
        self.assertEqual(r5.candidate_k, MAX_CANDIDATE_K)
        self.assertEqual(r5.max_total_passages, MAX_TOTAL_PASSAGES)

        # <2, >5, duplicates, invalid/empty IDs, blank focus rejected
        invalid_payloads: list[dict[str, Any]] = [
            {"doc_ids": ["doc_alpha"]},
            {"doc_ids": ["d1", "d2", "d3", "d4", "d5", "d6"]},
            {"doc_ids": ["doc_alpha", "doc_alpha"]},
            {"doc_ids": ["doc_alpha", "doc_beta", "doc_alpha"]},
            {"doc_ids": ["doc_alpha", "   "]},
            {"doc_ids": ["doc_alpha", "x" * 129]},
            {"doc_ids": ["doc_alpha", "doc_beta"], "focus_topic": "   "},
            {"doc_ids": ["doc_alpha", "doc_beta"], "candidate_k": 0},
            {"doc_ids": ["doc_alpha", "doc_beta"], "candidate_k": 51},
            {"doc_ids": ["doc_alpha", "doc_beta"], "max_total_passages": 1},
            {"doc_ids": ["doc_alpha", "doc_beta"], "max_total_passages": 26},
            {"doc_ids": ["doc_a", "doc_b", "doc_c"], "max_total_passages": 2},
            {"doc_ids": ["doc_alpha", "doc_beta"], "top_k_per_doc": True},
            {"doc_ids": ["doc_alpha", "doc_beta"], "candidate_k": True},
            {"doc_ids": ["doc_alpha", "doc_beta"], "max_total_passages": False},
            {"doc_ids": ["doc_alpha", "doc_beta"], "max_candidate_pairs": True},
            {"doc_ids": ["doc_alpha", "doc_beta"], "candidate_k": 1.5},
            {"doc_ids": ["doc_alpha", "doc_beta"], "unknown_field": 1},
        ]
        for bad in invalid_payloads:
            with self.subTest(payload=bad):
                with self.assertRaises(ValidationError):
                    DocumentCompareRequest(**bad)

        # Response invariant prevents claiming verified when rejected findings exist or semantic check=True
        base_resp = {
            "comparison_id": uuid.uuid4(),
            "focus_topic": None,
            "selected_doc_ids": ["doc_alpha", "doc_beta"],
            "documents": [],
            "per_doc_passage_counts": {"doc_alpha": 1, "doc_beta": 1},
            "coverage_warnings": [],
            "claims": [],
            "findings": [],
            "counts": {
                "selected_document_count": 2,
                "total_passages_retrieved": 2,
                "raw_extracted_claim_count": 0,
                "extracted_claim_count": 0,
                "claim_rejection_count": 0,
                "comparable_pair_count": 0,
                "incomparable_pair_count": 0,
                "excluded_same_doc_count": 0,
                "excluded_same_chunk_count": 0,
                "insufficient_evidence_pair_count": 0,
                "skipped_over_cap_count": 0,
                "verified_finding_count": 0,
                "rejected_finding_count": 1,
                "contradiction_count": 0,
                "no_contradiction_count": 0,
                "incomparable_count": 0,
                "uncertain_count": 0,
                "insufficient_evidence_count": 0,
            },
            "abstained": True,
            "abstention_reason": "Rejected",
            "verification_status": "verified",
            "verification_is_valid": True,
            "semantic_faithfulness_checked": False,
            "verification_limitations": "Structural only",
            "rejection_reasons": ["Bad provenance"],
        }
        with self.assertRaises(ValidationError):
            DocumentCompareResponse(**base_resp)
        with self.assertRaises(ValidationError):
            DocumentCompareResponse(
                **{
                    **base_resp,
                    "verification_status": "rejected",
                    "verification_is_valid": False,
                    "semantic_faithfulness_checked": True,
                }
            )

    def test_service_end_to_end_pipeline_order_and_outcomes(self) -> None:
        order_log: list[str] = []

        inner_dispatcher = self.dispatcher

        class _OrderDispatcher:
            def retrieve(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                order_log.append(f"retrieve:{kwargs.get('doc_id')}")
                return inner_dispatcher.retrieve(*args, **kwargs)

        def _fake_extract_gen(**kwargs: Any) -> str:
            order_log.append("extract")
            prompt = kwargs["user_prompt"]
            # Emit one valid grounded claim per supplied passage
            claims_out = []
            if "doc_alpha_p0002_c0001" in prompt:
                claims_out.append(
                    {
                        "doc_id": "doc_alpha",
                        "document_title": "Alpha Model Study",
                        "chunk_id": "doc_alpha_p0002_c0001",
                        "page": 2,
                        "claim_text": "RetrieverX metric SQuAD F1 reached 88.4 on dev split.",
                        "topic": "RetrieverX SQuAD F1 performance",
                        "metric": "F1",
                        "dataset": "SQuAD",
                        "setting": "dev split",
                        "reported_value": "88.4",
                        "polarity": "positive",
                        "evidence_span": "RetrieverX SQuAD F1 reached 88.4 on dev split",
                    }
                )
            if "doc_beta_p0004_c0001" in prompt:
                claims_out.append(
                    {
                        "doc_id": "doc_beta",
                        "document_title": "Beta Replication Study",
                        "chunk_id": "doc_beta_p0004_c0001",
                        "page": 4,
                        "claim_text": "RetrieverX metric SQuAD F1 dropped to 74.1 on dev split.",
                        "topic": "RetrieverX SQuAD F1 performance",
                        "metric": "F1",
                        "dataset": "SQuAD",
                        "setting": "dev split",
                        "reported_value": "74.1",
                        "polarity": "negative",
                        "evidence_span": "RetrieverX SQuAD F1 dropped to 74.1 on dev split",
                    }
                )
            if "doc_shared_p0001_c0001" in prompt:
                claims_out.append(
                    {
                        "doc_id": "doc_shared",
                        "document_title": "Shared Benchmark Paper",
                        "chunk_id": "doc_shared_p0001_c0001",
                        "page": 1,
                        "claim_text": "RetrieverX metric SQuAD F1 reached 88.4 on dev split.",
                        "topic": "RetrieverX SQuAD F1 performance",
                        "metric": "F1",
                        "dataset": "SQuAD",
                        "setting": "dev split",
                        "reported_value": "88.4",
                        "polarity": "positive",
                        "evidence_span": "RetrieverX SQuAD F1 reached 88.4 on dev split",
                    }
                )
            return json.dumps({"claims": claims_out})

        def _fake_detect_gen(**kwargs: Any) -> str:
            order_log.append("detect")
            import re

            pids = re.findall(r'pair_id="([^"]+)"', kwargs["user_prompt"])
            comparisons = []
            for idx, pid in enumerate(pids):
                if idx == 0:
                    comparisons.append(
                        {
                            "pair_id": pid,
                            "outcome": "contradiction",
                            "category": "opposite_numerical",
                            "explanation": "88.4 vs 74.1 F1 on SQuAD dev split.",
                            "confidence": "high",
                        }
                    )
                elif idx == 1:
                    comparisons.append(
                        {
                            "pair_id": pid,
                            "outcome": "no_contradiction",
                            "category": None,
                            "explanation": "Both report 88.4 F1 on SQuAD dev split.",
                            "confidence": "high",
                        }
                    )
                else:
                    comparisons.append(
                        {
                            "pair_id": pid,
                            "outcome": "uncertain",
                            "category": None,
                            "explanation": "Insufficient overlap on replication baseline.",
                            "confidence": "low",
                            "uncertainty_reason": "Baseline configuration differs slightly.",
                        }
                    )
            return json.dumps({"comparisons": comparisons})

        verifier = CitationVerifier()
        orig_verify = verifier.verify_contradictions

        class _OrderVerifier(CitationVerifier):
            def verify_contradictions(self, findings: Any, trusted_claims: Any) -> Any:
                order_log.append("verify")
                return orig_verify(findings, trusted_claims)

        spy_verifier = _OrderVerifier()
        extractor = GeminiClaimExtractor(text_generator=_fake_extract_gen)
        detector = GeminiContradictionDetector(
            text_generator=_fake_detect_gen,
            verifier=spy_verifier,
        )

        with self.SessionFactory() as db:
            res = compare_documents(
                db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_beta", "doc_shared"],
                dispatcher=_OrderDispatcher(),
                claim_extractor=extractor,
                contradiction_detector=detector,
                verifier=spy_verifier,
                focus_topic="SQuAD F1 metric",
            )

        self.assertEqual(
            order_log[:4],
            ["retrieve:doc_alpha", "retrieve:doc_beta", "retrieve:doc_shared", "extract"],
        )
        self.assertEqual(order_log[4:], ["detect", "verify", "verify"])
        self.assertEqual(res["verification_status"], "verified")
        self.assertTrue(res["verification_is_valid"])
        self.assertFalse(res["semantic_faithfulness_checked"])
        self.assertFalse(res["abstained"])
        self.assertEqual(res["counts"]["contradiction_count"], 1)
        self.assertEqual(res["counts"]["no_contradiction_count"], 1)
        self.assertEqual(res["counts"]["uncertain_count"], 1)
        self.assertEqual(res["counts"]["verified_finding_count"], 3)
        self.assertEqual(res["selected_doc_ids"], ["doc_alpha", "doc_beta", "doc_shared"])
        self.assertEqual(res["per_doc_passage_counts"]["doc_shared"], 1)
        self.assertEqual(len(res["coverage_warnings"]), 0)

    def test_service_edge_cases_coverage_verification_and_failures(self) -> None:
        extractor = GeminiClaimExtractor(
            text_generator=lambda **_kw: json.dumps({"claims": []})
        )
        detector = GeminiContradictionDetector(
            text_generator=lambda **_kw: json.dumps({"comparisons": []})
        )
        verifier = CitationVerifier()

        with self.SessionFactory() as db:
            # 1) Missing, cross-tenant, legacy, and pending documents -> generic ComparisonNotFoundError
            msgs: set[str] = set()
            for bad_doc in (
                "does_not_exist",
                "doc_bob_private",
                "doc_legacy_unowned",
                "doc_pending",
            ):
                with self.assertRaises(ComparisonNotFoundError) as ctx:
                    compare_documents(
                        db,
                        user_id=self.alice.id,
                        doc_ids=["doc_alpha", bad_doc],
                        dispatcher=self.dispatcher,
                        claim_extractor=extractor,
                        contradiction_detector=detector,
                        verifier=verifier,
                    )
                msgs.add(str(ctx.exception))
            self.assertEqual(len(msgs), 1)

            # 2) Zero-passage document yields coverage warning & has_sufficient_evidence=False
            res_zero_one = compare_documents(
                db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_empty_query_miss"],
                dispatcher=self.dispatcher,
                claim_extractor=extractor,
                contradiction_detector=detector,
                verifier=verifier,
                focus_topic="alpha metric SQuAD",
            )
            # doc_empty_query_miss may get matched by BM25 only if words overlap; enforce 0 via custom dispatcher for determinism
            self.assertTrue(res_zero_one["abstained"])

            class _ZeroForBetaDispatcher:
                def retrieve(self, **kwargs: Any) -> list[dict[str, Any]]:
                    if kwargs.get("doc_id") == "doc_beta":
                        return []
                    return self.inner(**kwargs)

                def __init__(self, inner: Any) -> None:
                    self.inner = inner

            res_cov = compare_documents(
                db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_beta"],
                dispatcher=_ZeroForBetaDispatcher(self.dispatcher.retrieve),
                claim_extractor=extractor,
                contradiction_detector=detector,
                verifier=verifier,
                focus_topic="alpha metric",
            )
            self.assertEqual(res_cov["per_doc_passage_counts"]["doc_beta"], 0)
            self.assertTrue(any("doc_beta" in w for w in res_cov["coverage_warnings"]))
            doc_beta_summary = [d for d in res_cov["documents"] if d["doc_id"] == "doc_beta"][0]
            self.assertFalse(doc_beta_summary["has_sufficient_evidence"])
            self.assertEqual(res_cov["verification_status"], "not_applicable")
            self.assertTrue(res_cov["verification_is_valid"])
            self.assertTrue(res_cov["abstained"])

            # 3) All documents yield 0 passages -> short-circuit cleanly without calling LLM
            class _EmptyDispatcher:
                def retrieve(self, **_kw: Any) -> list[dict[str, Any]]:
                    return []

            class _FailIfCalledExtractor(BaseClaimExtractor):
                def extract(self, *_a: Any, **_kw: Any) -> ClaimExtractionResult:
                    raise AssertionError("Extractor should not run when 0 passages were retrieved.")

            res_empty = compare_documents(
                db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_beta"],
                dispatcher=_EmptyDispatcher(),
                claim_extractor=_FailIfCalledExtractor(),
                contradiction_detector=detector,
                verifier=verifier,
            )
            self.assertEqual(res_empty["verification_status"], "not_applicable")
            self.assertTrue(res_empty["verification_is_valid"])
            self.assertTrue(res_empty["abstained"])
            self.assertEqual(len(res_empty["coverage_warnings"]), 2)

            # 4) Incomparable + insufficient_evidence distinct outcomes preserved
            class _TwoDocClaimExtractor(BaseClaimExtractor):
                def extract(self, passages: Any, *, focus_topic: str | None = None) -> ClaimExtractionResult:
                    by_doc = {p["doc_id"]: p for p in passages}
                    c_a = _base_claim_from_passage(
                        by_doc["doc_alpha"],
                        claim_id="ca1",
                        claim_text="Alpha RetrieverX SQuAD F1 reached 88.4 on dev split.",
                        topic="RetrieverX SQuAD F1",
                        metric="F1",
                        dataset="SQuAD",
                    )
                    c_b = _base_claim_from_passage(
                        by_doc["doc_latency"],
                        claim_id="cb1",
                        claim_text="Beta RetrieverX latency improved on Natural Questions.",
                        topic="RetrieverX latency",
                        metric="latency",
                        dataset="Natural Questions",
                        reported_value="10 ms",
                    )
                    return ClaimExtractionResult(
                        claims=[c_a, c_b],
                        source_passage_count=len(passages),
                        raw_claim_count=2,
                        rejected_count=0,
                    )

            res_incomp = compare_documents(
                db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_latency"],
                dispatcher=self.dispatcher,
                claim_extractor=_TwoDocClaimExtractor(),
                contradiction_detector=GeminiContradictionDetector(
                    text_generator=lambda **_kw: "{}"
                ),
                verifier=verifier,
                focus_topic="metric",
            )
            self.assertEqual(res_incomp["verification_status"], "verified")
            self.assertEqual(res_incomp["counts"]["incomparable_count"], 1)
            self.assertEqual(res_incomp["counts"]["no_contradiction_count"], 0)

            # 5) Partial verification & fully rejected verification & provenance mismatch
            class _MatchedClaimsExtractor(BaseClaimExtractor):
                def extract(self, passages: Any, *, focus_topic: str | None = None) -> ClaimExtractionResult:
                    by_doc = {p["doc_id"]: p for p in passages}
                    return ClaimExtractionResult(
                        claims=[
                            _base_claim_from_passage(
                                by_doc["doc_alpha"],
                                claim_id="ca1",
                                claim_text="Alpha metric SQuAD F1 reached 88.4 on dev split.",
                            ),
                            _base_claim_from_passage(
                                by_doc["doc_beta"],
                                claim_id="cb1",
                                claim_text="Beta metric SQuAD F1 dropped to 74.1 on dev split.",
                                polarity="negative",
                            ),
                        ],
                        source_passage_count=len(passages),
                        raw_claim_count=2,
                    )

            class _PartialDetector(BaseContradictionDetector):
                def detect(self, claims: Any, **_kw: Any) -> ContradictionAnalysisResult:
                    c_list = list(claims)
                    valid_f = ContradictionFinding(
                        finding_id="cmp::valid_1",
                        outcome="contradiction",
                        category="opposite_numerical",
                        claim_a_id=c_list[0].claim_id,
                        doc_a_id=c_list[0].doc_id,
                        doc_a_title=c_list[0].document_title,
                        chunk_a_id=c_list[0].chunk_id,
                        page_a=c_list[0].page,
                        claim_a_text=c_list[0].claim_text,
                        source_excerpt_a=c_list[0].source_excerpt,
                        claim_b_id=c_list[1].claim_id,
                        doc_b_id=c_list[1].doc_id,
                        doc_b_title=c_list[1].document_title,
                        chunk_b_id=c_list[1].chunk_id,
                        page_b=c_list[1].page,
                        claim_b_text=c_list[1].claim_text,
                        source_excerpt_b=c_list[1].source_excerpt,
                        explanation="Conflicting scores.",
                        confidence="high",
                    )
                    bad_f = valid_f.model_copy(
                        update={"finding_id": "cmp::tampered_2", "page_a": 999}
                    )
                    return ContradictionAnalysisResult(
                        findings=[valid_f, bad_f],
                        comparable_pair_count=2,
                        verification_is_valid=True,
                    )

            res_partial = compare_documents(
                db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_beta"],
                dispatcher=self.dispatcher,
                claim_extractor=_MatchedClaimsExtractor(),
                contradiction_detector=_PartialDetector(),
                verifier=verifier,
                focus_topic="metric",
            )
            self.assertEqual(res_partial["verification_status"], "partially_verified")
            self.assertFalse(res_partial["verification_is_valid"])
            self.assertEqual(res_partial["counts"]["verified_finding_count"], 1)
            self.assertEqual(res_partial["counts"]["rejected_finding_count"], 1)
            self.assertEqual(len(res_partial["findings"]), 1)

            class _AllRejectedDetector(BaseContradictionDetector):
                def detect(self, claims: Any, **_kw: Any) -> ContradictionAnalysisResult:
                    c_list = list(claims)
                    bad_f = ContradictionFinding(
                        finding_id="cmp::all_bad",
                        outcome="insufficient_evidence",
                        category=None,
                        claim_a_id=c_list[0].claim_id,
                        doc_a_id="forged_doc_id",
                        doc_a_title=c_list[0].document_title,
                        chunk_a_id=c_list[0].chunk_id,
                        page_a=c_list[0].page,
                        claim_a_text=c_list[0].claim_text,
                        source_excerpt_a=c_list[0].source_excerpt,
                        claim_b_id=c_list[1].claim_id,
                        doc_b_id=c_list[1].doc_id,
                        doc_b_title=c_list[1].document_title,
                        chunk_b_id=c_list[1].chunk_id,
                        page_b=c_list[1].page,
                        claim_b_text=c_list[1].claim_text,
                        source_excerpt_b=c_list[1].source_excerpt,
                        explanation="Insufficient.",
                        confidence="low",
                    )
                    return ContradictionAnalysisResult(
                        findings=[bad_f],
                        comparable_pair_count=1,
                        verification_is_valid=True,
                    )

            res_rej = compare_documents(
                db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_beta"],
                dispatcher=self.dispatcher,
                claim_extractor=_MatchedClaimsExtractor(),
                contradiction_detector=_AllRejectedDetector(),
                verifier=verifier,
                focus_topic="metric",
            )
            self.assertEqual(res_rej["verification_status"], "rejected")
            self.assertFalse(res_rej["verification_is_valid"])
            self.assertTrue(res_rej["abstained"])
            self.assertEqual(res_rej["findings"], [])
            self.assertEqual(res_rej["counts"]["rejected_finding_count"], 1)

            # 5b) Claim-level provenance mismatch from untrusted extractor is filtered before detection
            class _ForgedDocClaimExtractor(BaseClaimExtractor):
                def extract(self, passages: Any, *, focus_topic: str | None = None) -> ClaimExtractionResult:
                    bad_claim = _base_claim_from_passage(
                        {
                            "doc_id": "doc_bob_private",
                            "document_title": "Bob Confidential Paper",
                            "chunk_id": "doc_bob_p0001_c0001",
                            "page": 1,
                            "text": "forged claim",
                        },
                        claim_id="forged_1",
                        claim_text="Forged private claim.",
                    )
                    return ClaimExtractionResult(
                        claims=[bad_claim],
                        source_passage_count=len(passages),
                        raw_claim_count=1,
                        rejected_count=0,
                    )

            res_forged_claim = compare_documents(
                db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_beta"],
                dispatcher=self.dispatcher,
                claim_extractor=_ForgedDocClaimExtractor(),
                contradiction_detector=detector,
                verifier=verifier,
            )
            self.assertEqual(res_forged_claim["claims"], [])
            self.assertEqual(res_forged_claim["counts"]["claim_rejection_count"], 1)
            self.assertEqual(res_forged_claim["verification_status"], "not_applicable")
            self.assertTrue(res_forged_claim["abstained"])

            # 5c) Strengthened claim source_excerpt & evidence_span provenance validation:
            #     - Correct metadata + fabricated source_excerpt -> rejected, never reaches detector
            #     - Correct metadata + source_excerpt + fabricated evidence_span -> rejected, never reaches detector
            #     - Valid grounded claim (with whitespace variation) -> accepted & reaches detector
            detector_seen_claims: list[str] = []

            class _RecordingDetector(BaseContradictionDetector):
                def detect(self, claims: Any, **_kw: Any) -> ContradictionAnalysisResult:
                    for c in claims:
                        detector_seen_claims.append(c.claim_id)
                    return ContradictionAnalysisResult(
                        findings=[],
                        comparable_pair_count=0,
                        abstained=False,
                        verification_is_valid=True,
                    )

            class _MixedProvenanceExtractor(BaseClaimExtractor):
                def extract(self, passages: Any, *, focus_topic: str | None = None) -> ClaimExtractionResult:
                    by_doc = {p["doc_id"]: p for p in passages}
                    pa = by_doc["doc_alpha"]
                    pb = by_doc["doc_beta"]

                    # Case A: valid doc_id/title/chunk_id/page, fabricated source_excerpt
                    bad_excerpt = _base_claim_from_passage(
                        pa,
                        claim_id="bad_excerpt_claim",
                        claim_text="Fabricated result on SQuAD.",
                    ).model_copy(
                        update={
                            "source_excerpt": "Fabricated source paragraph that does not exist in chunk."
                        }
                    )
                    # Case B: valid doc_id/title/chunk_id/page/source_excerpt, fabricated evidence_span
                    bad_span = _base_claim_from_passage(
                        pb,
                        claim_id="bad_span_claim",
                        claim_text="Beta metric RetrieverX SQuAD F1 dropped to 74.1.",
                    ).model_copy(
                        update={
                            "evidence_span": "completely invented span 99.9%"
                        }
                    )
                    # Case C: valid claim with whitespace variation in source_excerpt & valid evidence_span
                    valid_ws = _base_claim_from_passage(
                        pa,
                        claim_id="valid_ws_claim",
                        claim_text="RetrieverX metric SQuAD F1 reached 88.4 on dev split.",
                    ).model_copy(
                        update={
                            "source_excerpt": "alpha   metric\nRetrieverX\tSQuAD F1 reached 88.4 on dev split.",
                            "evidence_span": "RetrieverX\t SQuAD F1 reached 88.4",
                        }
                    )
                    return ClaimExtractionResult(
                        claims=[bad_excerpt, bad_span, valid_ws],
                        source_passage_count=len(passages),
                        raw_claim_count=3,
                        rejected_count=0,
                    )

            res_prov_mix = compare_documents(
                db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_beta"],
                dispatcher=self.dispatcher,
                claim_extractor=_MixedProvenanceExtractor(),
                contradiction_detector=_RecordingDetector(),
                verifier=verifier,
                focus_topic="RetrieverX SQuAD",
            )
            self.assertEqual(detector_seen_claims, ["valid_ws_claim"])
            self.assertEqual([c["claim_id"] for c in res_prov_mix["claims"]], ["valid_ws_claim"])
            self.assertEqual(res_prov_mix["counts"]["claim_rejection_count"], 2)
            self.assertEqual(res_prov_mix["counts"]["extracted_claim_count"], 1)
            self.assertEqual(res_prov_mix["verification_status"], "not_applicable")
            self.assertTrue(res_prov_mix["abstained"])
            self.assertTrue(
                any("source_excerpt" in r for r in res_prov_mix["rejection_reasons"])
            )
            self.assertTrue(
                any("evidence_span" in r for r in res_prov_mix["rejection_reasons"])
            )

            # When ALL claims fail excerpt/span provenance, detector is NOT invoked and service abstains
            detector_seen_claims.clear()

            class _AllBadProvenanceExtractor(BaseClaimExtractor):
                def extract(self, passages: Any, *, focus_topic: str | None = None) -> ClaimExtractionResult:
                    pa = next(p for p in passages if p["doc_id"] == "doc_alpha")
                    return ClaimExtractionResult(
                        claims=[
                            _base_claim_from_passage(
                                pa,
                                claim_id="only_bad_excerpt",
                                claim_text="Alpha reached 10.0.",
                            ).model_copy(
                                update={"source_excerpt": "Unrelated fabricated excerpt text."}
                            )
                        ],
                        source_passage_count=len(passages),
                        raw_claim_count=1,
                        rejected_count=0,
                    )

            res_all_bad_prov = compare_documents(
                db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_beta"],
                dispatcher=self.dispatcher,
                claim_extractor=_AllBadProvenanceExtractor(),
                contradiction_detector=_RecordingDetector(),
                verifier=verifier,
                focus_topic="RetrieverX SQuAD",
            )
            self.assertEqual(detector_seen_claims, [])
            self.assertEqual(res_all_bad_prov["claims"], [])
            self.assertEqual(res_all_bad_prov["counts"]["claim_rejection_count"], 1)
            self.assertTrue(res_all_bad_prov["abstained"])

            # 5d) Conservative claim_text lexical & numeric grounding check:
            #     - Fabricated numeric result in claim_text (keeping valid metadata, excerpt, span) -> rejected
            #     - Off-topic fabricated claim_text (keeping valid metadata, excerpt, span) -> rejected
            #     - Legitimate paraphrase (not exact substring) -> accepted & reaches detector
            detector_seen_claims.clear()

            class _ClaimTextGroundingExtractor(BaseClaimExtractor):
                def extract(self, passages: Any, *, focus_topic: str | None = None) -> ClaimExtractionResult:
                    by_doc = {p["doc_id"]: p for p in passages}
                    pa = by_doc["doc_alpha"]
                    pb = by_doc["doc_beta"]

                    fabricated_number = _base_claim_from_passage(
                        pa,
                        claim_id="fab_num_claim",
                        claim_text="RetrieverX metric SQuAD F1 reached 95.2 on dev split.",
                    ).model_copy(
                        update={
                            "source_excerpt": pa["text"],
                            "evidence_span": "RetrieverX SQuAD F1 reached 88.4",
                        }
                    )
                    fabricated_lexical = _base_claim_from_passage(
                        pb,
                        claim_id="fab_lex_claim",
                        claim_text="Quantum annealing solved protein folding cryptography cleanly.",
                    ).model_copy(
                        update={
                            "source_excerpt": pb["text"],
                            "evidence_span": "RetrieverX SQuAD F1 dropped to 74.1",
                        }
                    )
                    valid_paraphrase = _base_claim_from_passage(
                        pa,
                        claim_id="valid_paraphrase_claim",
                        claim_text="On the SQuAD dev split, RetrieverX attained an F1 score of 88.4.",
                    ).model_copy(
                        update={
                            "source_excerpt": "alpha   metric\nRetrieverX\tSQuAD F1 reached 88.4 on dev split.",
                            "evidence_span": "RetrieverX\t SQuAD F1 reached 88.4",
                        }
                    )
                    return ClaimExtractionResult(
                        claims=[fabricated_number, fabricated_lexical, valid_paraphrase],
                        source_passage_count=len(passages),
                        raw_claim_count=3,
                        rejected_count=0,
                    )

            res_claim_grounding = compare_documents(
                db,
                user_id=self.alice.id,
                doc_ids=["doc_alpha", "doc_beta"],
                dispatcher=self.dispatcher,
                claim_extractor=_ClaimTextGroundingExtractor(),
                contradiction_detector=_RecordingDetector(),
                verifier=verifier,
                focus_topic="RetrieverX SQuAD",
            )
            self.assertEqual(detector_seen_claims, ["valid_paraphrase_claim"])
            self.assertEqual(
                [c["claim_id"] for c in res_claim_grounding["claims"]],
                ["valid_paraphrase_claim"],
            )
            self.assertEqual(res_claim_grounding["counts"]["claim_rejection_count"], 2)
            self.assertEqual(res_claim_grounding["counts"]["extracted_claim_count"], 1)
            self.assertFalse(res_claim_grounding["semantic_faithfulness_checked"])
            self.assertTrue(
                any("95.2" in r for r in res_claim_grounding["rejection_reasons"])
            )
            self.assertTrue(
                any("ungrounded substantive terms" in r for r in res_claim_grounding["rejection_reasons"])
            )
            # Sanitized rejection reasons must not leak complete source passage text
            for reason in res_claim_grounding["rejection_reasons"]:
                self.assertNotIn("alpha metric RetrieverX SQuAD F1 reached 88.4 on dev split.", reason)
                self.assertNotIn("beta metric RetrieverX SQuAD F1 dropped to 74.1 on dev split.", reason)

            # 6) LLM error classification (transient 503 vs malformed 502 vs config 503) & secret safety
            secret = "AIzaSySecretComparisonTest999"
            for code in (429, 502, 503, 504):
                with self.subTest(transient_code=code):
                    bad_ext = GeminiClaimExtractor(
                        text_generator=lambda **_kw: (_ for _ in ()).throw(
                            LLMError(f"status={code} key={secret}")
                        )
                    )
                    with self.assertRaises(ComparisonProviderTemporaryError) as temp_ctx:
                        compare_documents(
                            db,
                            user_id=self.alice.id,
                            doc_ids=["doc_alpha", "doc_beta"],
                            dispatcher=self.dispatcher,
                            claim_extractor=bad_ext,
                            contradiction_detector=detector,
                            verifier=verifier,
                        )
                    self.assertNotIn(secret, str(temp_ctx.exception))

            bad_json_ext = GeminiClaimExtractor(
                text_generator=lambda **_kw: "not-json{raw_secret_" + secret
            )
            with self.assertRaises(ComparisonProviderError) as prov_ctx:
                compare_documents(
                    db,
                    user_id=self.alice.id,
                    doc_ids=["doc_alpha", "doc_beta"],
                    dispatcher=self.dispatcher,
                    claim_extractor=bad_json_ext,
                    contradiction_detector=detector,
                    verifier=verifier,
                )
            self.assertNotIn(secret, str(prov_ctx.exception))

            bad_cfg_ext = GeminiClaimExtractor(
                text_generator=lambda **_kw: (_ for _ in ()).throw(
                    LLMConfigurationError("Missing key")
                )
            )
            with self.assertRaises(ComparisonConfigurationError):
                compare_documents(
                    db,
                    user_id=self.alice.id,
                    doc_ids=["doc_alpha", "doc_beta"],
                    dispatcher=self.dispatcher,
                    claim_extractor=bad_cfg_ext,
                    contradiction_detector=detector,
                    verifier=verifier,
                )

    def test_api_endpoint_auth_http_codes_and_response_schema(self) -> None:
        def _fake_extract_gen(**kwargs: Any) -> str:
            prompt = kwargs["user_prompt"]
            claims_out = []
            if "doc_alpha_p0002_c0001" in prompt:
                claims_out.append(
                    {
                        "doc_id": "doc_alpha",
                        "document_title": "Alpha Model Study",
                        "chunk_id": "doc_alpha_p0002_c0001",
                        "page": 2,
                        "claim_text": "RetrieverX metric SQuAD F1 reached 88.4 on dev split.",
                        "topic": "RetrieverX SQuAD F1 performance",
                        "metric": "F1",
                        "dataset": "SQuAD",
                        "setting": "dev split",
                        "reported_value": "88.4",
                        "polarity": "positive",
                    }
                )
            if "doc_beta_p0004_c0001" in prompt:
                claims_out.append(
                    {
                        "doc_id": "doc_beta",
                        "document_title": "Beta Replication Study",
                        "chunk_id": "doc_beta_p0004_c0001",
                        "page": 4,
                        "claim_text": "RetrieverX metric SQuAD F1 dropped to 74.1 on dev split.",
                        "topic": "RetrieverX SQuAD F1 performance",
                        "metric": "F1",
                        "dataset": "SQuAD",
                        "setting": "dev split",
                        "reported_value": "74.1",
                        "polarity": "negative",
                    }
                )
            return json.dumps({"claims": claims_out})

        def _fake_detect_gen(**kwargs: Any) -> str:
            import re

            pids = re.findall(r'pair_id="([^"]+)"', kwargs["user_prompt"])
            return json.dumps(
                {
                    "comparisons": [
                        {
                            "pair_id": pid,
                            "outcome": "contradiction",
                            "category": "opposite_numerical",
                            "explanation": "88.4 vs 74.1 on SQuAD.",
                            "confidence": "high",
                        }
                        for pid in pids
                    ]
                }
            )

        extractor = GeminiClaimExtractor(text_generator=_fake_extract_gen)
        detector = GeminiContradictionDetector(text_generator=_fake_detect_gen)

        with self._build_client(
            claim_extractor=extractor,
            contradiction_detector=detector,
        ) as client:
            # 1) Auth required (no token, guest token)
            r_unauth = client.post(
                "/documents/compare",
                json={"doc_ids": ["doc_alpha", "doc_beta"]},
            )
            self.assertEqual(r_unauth.status_code, 401)

            r_guest = client.post(
                "/documents/compare",
                headers={"Authorization": f"Bearer {self.guest_token}"},
                json={"doc_ids": ["doc_alpha", "doc_beta"]},
            )
            self.assertEqual(r_guest.status_code, 401)

            # 2) Valid request -> 200 DocumentCompareResponse
            r_ok = client.post(
                "/documents/compare",
                headers={"Authorization": f"Bearer {self.alice_token}"},
                json={
                    "doc_ids": ["doc_alpha", "doc_beta"],
                    "focus_topic": "SQuAD F1 metric",
                    "top_k_per_doc": 2,
                    "candidate_k": 10,
                    "max_total_passages": 4,
                    "max_candidate_pairs": 10,
                },
            )
            self.assertEqual(r_ok.status_code, 200)
            body = r_ok.json()
            validated = DocumentCompareResponse(**body)
            self.assertEqual(validated.verification_status, "verified")
            self.assertTrue(validated.verification_is_valid)
            self.assertFalse(validated.semantic_faithfulness_checked)
            self.assertEqual(validated.counts.contradiction_count, 1)
            self.assertEqual(validated.selected_doc_ids, ["doc_alpha", "doc_beta"])

            # 2b) 5-document comparison -> 200 valid response preserving per-doc passage counts
            r_five = client.post(
                "/documents/compare",
                headers={"Authorization": f"Bearer {self.alice_token}"},
                json={
                    "doc_ids": [
                        "doc_alpha",
                        "doc_beta",
                        "doc_shared",
                        "doc_alice_extra1",
                        "doc_alice_extra2",
                    ],
                    "focus_topic": "RetrieverX SQuAD",
                    "top_k_per_doc": 1,
                    "max_total_passages": 5,
                },
            )
            self.assertEqual(r_five.status_code, 200)
            body_five = DocumentCompareResponse(**r_five.json())
            self.assertEqual(len(body_five.selected_doc_ids), 5)
            self.assertEqual(body_five.counts.selected_document_count, 5)

            # 3) Cross-tenant / missing / pending docs -> identical generic 404
            details: set[str] = set()
            for forbidden_doc in ("doc_bob_private", "doc_legacy_unowned", "doc_pending", "missing_doc"):
                r_404 = client.post(
                    "/documents/compare",
                    headers={"Authorization": f"Bearer {self.alice_token}"},
                    json={"doc_ids": ["doc_alpha", forbidden_doc]},
                )
                self.assertEqual(r_404.status_code, 404)
                details.add(r_404.json()["detail"])
            self.assertEqual(len(details), 1)

            # 4) Invalid schema -> 422 actual payload & OpenAPI schema alignment
            r_422 = client.post(
                "/documents/compare",
                headers={"Authorization": f"Bearer {self.alice_token}"},
                json={"doc_ids": ["doc_alpha", "doc_alpha"]},
            )
            self.assertEqual(r_422.status_code, 422)
            body_422 = r_422.json()
            self.assertIsInstance(body_422.get("detail"), list)
            self.assertGreaterEqual(len(body_422["detail"]), 1)
            parsed_422 = HTTPValidationErrorResponse.model_validate(body_422)
            self.assertEqual(parsed_422.detail[0].loc[:2], ["body", "doc_ids"])

            openapi = client.get("/openapi.json").json()
            compare_responses = openapi["paths"]["/documents/compare"]["post"]["responses"]
            self.assertEqual(
                set(compare_responses.keys()),
                {"200", "401", "404", "422", "502", "503"},
            )
            ref_422 = compare_responses["422"]["content"]["application/json"]["schema"]["$ref"]
            schema_name_422 = ref_422.rsplit("/", 1)[-1]
            schema_422 = openapi["components"]["schemas"][schema_name_422]
            self.assertEqual(schema_422["properties"]["detail"]["type"], "array")
            item_ref = schema_422["properties"]["detail"]["items"]["$ref"]
            item_schema_name = item_ref.rsplit("/", 1)[-1]
            item_schema = openapi["components"]["schemas"][item_schema_name]
            self.assertTrue({"loc", "msg", "type"}.issubset(set(item_schema["required"])))
            for err_item in body_422["detail"]:
                for req_key in item_schema["required"]:
                    self.assertIn(req_key, err_item)

            # 4b) Service-level ComparisonValidationError also returns 422 conforming to HTTPValidationErrorResponse
            leaked_secret = "AIzaSyServiceValSecret12345"
            with patch(
                "app.api.comparisons.compare_documents",
                side_effect=ComparisonValidationError(
                    f"max_total_passages (2) must be at least 3 (ref={leaked_secret})."
                ),
            ):
                r_svc_422 = client.post(
                    "/documents/compare",
                    headers={"Authorization": f"Bearer {self.alice_token}"},
                    json={"doc_ids": ["doc_alpha", "doc_beta"]},
                )
            self.assertEqual(r_svc_422.status_code, 422)
            body_svc_422 = r_svc_422.json()
            self.assertIsInstance(body_svc_422.get("detail"), list)
            parsed_svc_422 = HTTPValidationErrorResponse.model_validate(body_svc_422)
            self.assertEqual(parsed_svc_422.detail[0].loc, ["body"])
            self.assertEqual(parsed_svc_422.detail[0].type, "value_error")
            self.assertIn("max_total_passages (2) must be at least 3", parsed_svc_422.detail[0].msg)
            self.assertNotIn(leaked_secret, parsed_svc_422.detail[0].msg)
            self.assertIn("[REDACTED]", parsed_svc_422.detail[0].msg)
            for err_item in body_svc_422["detail"]:
                for req_key in item_schema["required"]:
                    self.assertIn(req_key, err_item)

        # 5) HTTP 503 on transient LLM error, 502 on malformed JSON, 503 on retrieval backend failure
        with self._build_client(
            claim_extractor=GeminiClaimExtractor(
                text_generator=lambda **_kw: (_ for _ in ()).throw(
                    LLMError("429 rate limit exceeded")
                )
            ),
            contradiction_detector=detector,
        ) as client_503:
            r_503 = client_503.post(
                "/documents/compare",
                headers={"Authorization": f"Bearer {self.alice_token}"},
                json={"doc_ids": ["doc_alpha", "doc_beta"]},
            )
            self.assertEqual(r_503.status_code, 503)

        with self._build_client(
            claim_extractor=GeminiClaimExtractor(
                text_generator=lambda **_kw: "<<<not valid json>>>"
            ),
            contradiction_detector=detector,
        ) as client_502:
            r_502 = client_502.post(
                "/documents/compare",
                headers={"Authorization": f"Bearer {self.alice_token}"},
                json={"doc_ids": ["doc_alpha", "doc_beta"]},
            )
            self.assertEqual(r_502.status_code, 502)

        class _BrokenDispatcher:
            def retrieve(self, **_kw: Any) -> list[dict[str, Any]]:
                raise RetrievalDispatcherError("Qdrant connection refused")

        with self._build_client(
            claim_extractor=extractor,
            contradiction_detector=detector,
            dispatcher=_BrokenDispatcher(),
        ) as client_ret:
            r_ret = client_ret.post(
                "/documents/compare",
                headers={"Authorization": f"Bearer {self.alice_token}"},
                json={"doc_ids": ["doc_alpha", "doc_beta"]},
            )
            self.assertEqual(r_ret.status_code, 503)


if __name__ == "__main__":
    unittest.main()
