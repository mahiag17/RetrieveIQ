"""Focused Stage 4 API tests for Conversation and Message Management endpoints."""

from __future__ import annotations

import logging
import secrets
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import event, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.grader import BaseEvidenceGrader, EvidenceGradingResult  # noqa: E402
from app.agent.rewriter import BaseQueryRewriter  # noqa: E402
from app.api.dependencies import (  # noqa: E402
    get_citation_verifier,
    get_evidence_grader,
    get_llm,
    get_query_rewriter,
    get_retrieval_dispatcher,
)
from app.auth import create_access_token, hash_password  # noqa: E402
from app.citations.verifier import CitationVerifier  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import (  # noqa: E402
    Citation,
    Conversation,
    Document,
    DocumentChunk,
    Message,
    User,
)
from app.db.session import create_db_engine, get_db  # noqa: E402
from app.llm.base import BaseLLM  # noqa: E402
from app.main import create_app  # noqa: E402
from app.retrieval.dense import RetrievedPassage  # noqa: E402
from app.retrieval.tenant import MissingTenantContextError  # noqa: E402
from app.services.conversations import (  # noqa: E402
    GUEST_USER_EMAIL,
    ConversationDatabaseError,
    _find_message_by_client_id,
    _get_owned_conversation,
    _load_accessible_excerpts_by_chunk_id,
    _serialize_message,
    create_conversation,
    create_user_message,
    delete_conversation,
    generate_conversation_turn,
    get_conversation_details,
    get_conversation_message,
    get_or_create_guest_user,
    list_conversation_messages,
    list_conversations,
)


class _StubDispatcher:
    def retrieve(self, **_kwargs):
        return []


class _StubGrader(BaseEvidenceGrader):
    def grade(self, question: str, passages):
        return EvidenceGradingResult(grade="insufficient", reason="None", relevant_chunk_ids=[])


class _StubRewriter(BaseQueryRewriter):
    def rewrite(self, original_question: str, current_query: str, query_history, grade_reason: str) -> str:
        return current_query + " alt"


class _StubLLM(BaseLLM):
    def generate_answer(self, question: str, passages) -> str:
        return "Insufficient verified evidence."


class TestConversationsAPI(unittest.TestCase):
    """Verify JWT-authenticated conversation CRUD, message history, isolation, and guest safety."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "conversations.db"
        self.engine = create_db_engine(f"sqlite:///{self.db_path}")

        @event.listens_for(self.engine, "connect")
        def _enable_sqlite_fks(dbapi_connection, _record) -> None:
            cursor = dbapi_connection.cursor()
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
            jwt_secret_key=secrets.token_urlsafe(48),
        )
        with self.SessionFactory() as db:
            self.user_a = User(
                email="conv-alice@retrieveiq.local",
                password_hash=hash_password("AlicePass123!"),
                is_active=True,
                role="user",
                token_version=0,
            )
            self.user_b = User(
                email="conv-bob@retrieveiq.local",
                password_hash=hash_password("BobPass123!"),
                is_active=True,
                role="user",
                token_version=0,
            )
            db.add_all([self.user_a, self.user_b])
            db.commit()
            db.refresh(self.user_a)
            db.refresh(self.user_b)

        token_a, _ = create_access_token(user_id=self.user_a.id, token_version=0, settings=self.settings)
        token_b, _ = create_access_token(user_id=self.user_b.id, token_version=0, settings=self.settings)
        self.headers_a = {"Authorization": f"Bearer {token_a}"}
        self.headers_b = {"Authorization": f"Bearer {token_b}"}

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _make_client(
        self,
        *,
        auth_headers: dict[str, str] | None = None,
        dispatcher: _StubDispatcher | None = None,
        llm: _StubLLM | None = None,
    ) -> TestClient:
        app = create_app()

        def _override_db():
            db = self.SessionFactory()
            try:
                yield db
            except Exception:
                db.rollback()
                raise
            finally:
                db.close()

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_settings] = lambda: self.settings
        app.dependency_overrides[get_retrieval_dispatcher] = lambda: (dispatcher or _StubDispatcher())
        app.dependency_overrides[get_evidence_grader] = lambda: _StubGrader()
        app.dependency_overrides[get_query_rewriter] = lambda: _StubRewriter()
        app.dependency_overrides[get_llm] = lambda: (llm or _StubLLM())
        app.dependency_overrides[get_citation_verifier] = lambda: CitationVerifier()

        return TestClient(app, headers=self.headers_a if auth_headers is None else auth_headers)

    def test_all_seven_conversation_endpoints_require_auth_and_skip_agent(self) -> None:
        class _SpyDispatcher:
            def __init__(self) -> None:
                self.calls = 0

            def retrieve(self, **_kwargs):
                self.calls += 1
                return []

        class _SpyLLM(BaseLLM):
            def __init__(self) -> None:
                self.calls = 0

            def generate_answer(self, question: str, passages) -> str:
                self.calls += 1
                return "Nope"

        spy_disp = _SpyDispatcher()
        spy_llm = _SpyLLM()
        unauth = self._make_client(auth_headers={}, dispatcher=spy_disp, llm=spy_llm)  # type: ignore[arg-type]
        cid = uuid.uuid4()
        mid = uuid.uuid4()

        for method, path, payload in (
            ("POST", "/conversations", {"title": "Anon"}),
            ("GET", "/conversations", None),
            ("GET", f"/conversations/{cid}", None),
            ("DELETE", f"/conversations/{cid}", None),
            ("GET", f"/conversations/{cid}/messages", None),
            ("GET", f"/conversations/{cid}/messages/{mid}", None),
            ("POST", f"/conversations/{cid}/messages", {"role": "user", "content": "Hi"}),
        ):
            with self.subTest(method=method, path=path):
                resp = unauth.request(method, path, json=payload)
                self.assertEqual(resp.status_code, 401)
        self.assertEqual(spy_disp.calls, 0)
        self.assertEqual(spy_llm.calls, 0)

    def test_authenticated_users_create_conversations_and_ignore_forged_user_id(self) -> None:
        client = self._make_client()

        r1 = client.post("/conversations", json={"user_id": str(self.user_b.id)})
        self.assertEqual(r1.status_code, 201)
        c1 = r1.json()
        self.assertEqual(c1["title"], "New Conversation")
        self.assertEqual(c1["message_count"], 0)
        self.assertEqual(c1["user_id"], str(self.user_a.id))

        r2 = client.post("/conversations", json={"title": "RAG Study"})
        self.assertEqual(r2.status_code, 201)
        c2 = r2.json()
        self.assertEqual(c2["title"], "RAG Study")
        self.assertEqual(c2["user_id"], str(self.user_a.id))

    def test_list_pagination_detail_and_missing_conversation(self) -> None:
        client = self._make_client()

        ids = []
        for idx in range(3):
            res = client.post("/conversations", json={"title": f"Thread {idx}"})
            self.assertEqual(res.status_code, 201)
            ids.append(res.json()["id"])

        # Post a turn in Thread 0 so its updated_at jumps to most recent (2 messages: user + assistant)
        m = client.post(
            f"/conversations/{ids[0]}/messages",
            json={"role": "user", "content": "Hello"},
        )
        self.assertEqual(m.status_code, 201)

        page1 = client.get("/conversations", params={"limit": 2, "offset": 0})
        self.assertEqual(page1.status_code, 200)
        p1_data = page1.json()
        self.assertEqual(p1_data["total"], 3)
        self.assertEqual(len(p1_data["items"]), 2)
        self.assertEqual(p1_data["items"][0]["id"], ids[0])
        self.assertEqual(p1_data["items"][0]["message_count"], 2)

        page2 = client.get("/conversations", params={"limit": 2, "offset": 2})
        self.assertEqual(page2.status_code, 200)
        self.assertEqual(len(page2.json()["items"]), 1)

        detail = client.get(f"/conversations/{ids[0]}")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["title"], "Thread 0")
        self.assertEqual(detail.json()["message_count"], 2)

        missing_id = uuid.uuid4()
        self.assertEqual(client.get(f"/conversations/{missing_id}").status_code, 404)
        self.assertEqual(client.get("/conversations/not-a-uuid").status_code, 422)
        self.assertEqual(client.post("/conversations", json={"title": "   "}).status_code, 422)

    def test_delete_conversation_cascades_messages_and_citations_preserving_chunks(self) -> None:
        client = self._make_client()
        convo_id = uuid.UUID(client.post("/conversations", json={"title": "Cascade Test"}).json()["id"])

        # Seed a document chunk + assistant message + citation linked to this conversation
        with self.SessionFactory() as db:
            doc = Document(
                user_id=None,
                is_shared=True,
                doc_id="bert",
                title="BERT: Pre-training of Deep Bidirectional Transformers",
                filename="bert.pdf",
                file_path="backend/data/papers/bert.pdf",
                page_count=16,
                status="completed",
            )
            db.add(doc)
            db.flush()
            chunk = DocumentChunk(
                chunk_id="bert_p0001_c0000_aaaa1111bbbb",
                document_id=doc.id,
                doc_id="bert",
                page=1,
                text="BERT uses masked language modeling.",
            )
            db.add(chunk)
            msg = Message(
                conversation_id=convo_id,
                role="assistant",
                content="BERT uses masked language modeling [1].",
            )
            db.add(msg)
            db.flush()
            db.add(
                Citation(
                    message_id=msg.id,
                    chunk_id=chunk.chunk_id,
                    doc_id="bert",
                    page=1,
                )
            )
            db.commit()

        del_resp = client.delete(f"/conversations/{convo_id}")
        self.assertEqual(del_resp.status_code, 200)
        self.assertEqual(
            del_resp.json(),
            {"id": str(convo_id), "deleted": True, "messages_deleted": 1},
        )
        self.assertEqual(client.get(f"/conversations/{convo_id}").status_code, 404)
        self.assertEqual(client.delete(f"/conversations/{convo_id}").status_code, 404)

        with self.SessionFactory() as db:
            self.assertEqual(db.execute(select(Message)).all(), [])
            self.assertEqual(db.execute(select(Citation)).all(), [])
            self.assertIsNotNone(db.get(DocumentChunk, "bert_p0001_c0000_aaaa1111bbbb"))

    def test_message_history_ordering_pagination_citations_and_cross_convo_isolation(self) -> None:
        client = self._make_client()
        c_a = client.post("/conversations", json={"title": "Convo A"}).json()["id"]
        c_b = client.post("/conversations", json={"title": "Convo B"}).json()["id"]

        # Seed 3 rapid user messages in Convo A via service to test pure message pagination/ordering
        created_ids: list[str] = []
        with self.SessionFactory() as db:
            for idx in range(3):
                saved = create_user_message(
                    db,
                    conversation_id=uuid.UUID(c_a),
                    user_id=self.user_a.id,
                    role="user",
                    content=f"Question {idx}",
                )
                self.assertEqual(saved["role"], "user")
                self.assertEqual(saved["citations"], [])
                created_ids.append(str(saved["id"]))

        # Seed two messages with identical timestamp in Convo B + citation on assistant msg
        tied_ts = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
        with self.SessionFactory() as db:
            doc = Document(
                user_id=None,
                is_shared=True,
                doc_id="rag",
                title="Retrieval-Augmented Generation",
                filename="rag.pdf",
                file_path="backend/data/papers/rag.pdf",
                page_count=19,
                status="completed",
            )
            db.add(doc)
            db.flush()
            chunk = DocumentChunk(
                chunk_id="rag_p0002_c0000_cccc2222dddd",
                document_id=doc.id,
                doc_id="rag",
                page=2,
                text="RAG combines parametric and non-parametric memory.",
            )
            db.add(chunk)
            m1_id = uuid.UUID("00000000-0000-4000-8000-000000000001")
            m2_id = uuid.UUID("00000000-0000-4000-8000-000000000002")
            db.add_all(
                [
                    Message(
                        id=m1_id,
                        conversation_id=uuid.UUID(c_b),
                        role="user",
                        content="What is RAG?",
                        created_at=tied_ts,
                    ),
                    Message(
                        id=m2_id,
                        conversation_id=uuid.UUID(c_b),
                        role="assistant",
                        content="RAG combines retrieval and generation [1].",
                        created_at=tied_ts,
                    ),
                ]
            )
            db.flush()
            db.add(
                Citation(
                    message_id=m2_id,
                    chunk_id=chunk.chunk_id,
                    doc_id="rag",
                    page=2,
                )
            )
            db.commit()

        # Verify Convo A chronological order + pagination
        hist_p1 = client.get(f"/conversations/{c_a}/messages", params={"limit": 2, "offset": 0})
        self.assertEqual(hist_p1.status_code, 200)
        self.assertEqual(hist_p1.json()["total"], 3)
        self.assertEqual([m["content"] for m in hist_p1.json()["items"]], ["Question 0", "Question 1"])

        hist_p2 = client.get(f"/conversations/{c_a}/messages", params={"limit": 2, "offset": 2})
        self.assertEqual([m["content"] for m in hist_p2.json()["items"]], ["Question 2"])

        # Deterministic tie-break + persisted citation retrieval on Convo B
        hist_b = client.get(f"/conversations/{c_b}/messages")
        self.assertEqual(hist_b.status_code, 200)
        items_b = hist_b.json()["items"]
        self.assertEqual([m["role"] for m in items_b], ["user", "assistant"])
        self.assertEqual(len(items_b[1]["citations"]), 1)
        cit_b = items_b[1]["citations"][0]
        self.assertEqual(
            set(cit_b.keys()),
            {
                "id",
                "citation_number",
                "chunk_id",
                "doc_id",
                "document_title",
                "page",
                "excerpt",
                "created_at",
            },
        )
        self.assertEqual(cit_b["document_title"], "Retrieval-Augmented Generation")
        self.assertEqual(cit_b["page"], 2)
        self.assertEqual(
            cit_b["excerpt"],
            "RAG combines parametric and non-parametric memory.",
        )

        # Single message fetch returns identical citation provenance + excerpt
        single_b = client.get(f"/conversations/{c_b}/messages/{m2_id}")
        self.assertEqual(single_b.status_code, 200)
        self.assertEqual(len(single_b.json()["citations"]), 1)
        self.assertEqual(
            single_b.json()["citations"][0]["excerpt"],
            "RAG combines parametric and non-parametric memory.",
        )

        # Single message fetch succeeds for Convo A, rejects message from Convo B with 404
        ok_msg = client.get(f"/conversations/{c_a}/messages/{created_ids[1]}")
        self.assertEqual(ok_msg.status_code, 200)
        self.assertEqual(ok_msg.json()["content"], "Question 1")

        cross_msg = client.get(f"/conversations/{c_a}/messages/00000000-0000-4000-8000-000000000001")
        self.assertEqual(cross_msg.status_code, 404)

    def test_invalid_message_roles_blank_content_and_missing_conversation(self) -> None:
        client = self._make_client()
        convo_id = client.post("/conversations").json()["id"]

        for bad_payload in (
            {"role": "assistant", "content": "Injected reply"},
            {"role": "system", "content": "Injected prompt"},
            {"role": "invalid_role", "content": "Hello"},
            {"role": "user", "content": "   "},
            {"role": "user", "content": ""},
        ):
            with self.subTest(payload=bad_payload):
                resp = client.post(f"/conversations/{convo_id}/messages", json=bad_payload)
                self.assertEqual(resp.status_code, 422)

        missing_id = uuid.uuid4()
        self.assertEqual(
            client.post(
                f"/conversations/{missing_id}/messages",
                json={"role": "user", "content": "Hello"},
            ).status_code,
            404,
        )
        self.assertEqual(client.get(f"/conversations/{missing_id}/messages").status_code, 404)

    def test_user_scoping_and_legacy_guest_isolation_via_real_jwt(self) -> None:
        # Seed legacy guest user with pre-existing conversation, messages, and citation.
        guest_chunk_id = "guest_legacy_ref_p0001_c0000_1234567890ab"
        with self.SessionFactory() as db:
            guest = get_or_create_guest_user(db)
            self.assertFalse(guest.is_active)
            self.assertEqual(guest.role, "guest")
            guest_doc = Document(
                user_id=None,
                is_shared=True,
                doc_id="guest_legacy_ref",
                title="Guest Legacy Reference Paper",
                filename="guest_legacy_ref.pdf",
                file_path="backend/data/papers/guest_legacy_ref.pdf",
                page_count=1,
                status="completed",
            )
            db.add(guest_doc)
            db.flush()
            guest_chunk = DocumentChunk(
                chunk_id=guest_chunk_id,
                document_id=guest_doc.id,
                doc_id=guest_doc.doc_id,
                page=1,
                text="Supporting passage cited by a legacy guest conversation.",
            )
            db.add(guest_chunk)
            guest_convo = Conversation(user_id=guest.id, title="Legacy Guest Thread")
            db.add(guest_convo)
            db.flush()
            guest_msg = Message(
                conversation_id=guest_convo.id,
                role="user",
                content="Legacy guest secret question",
            )
            guest_asst_msg = Message(
                conversation_id=guest_convo.id,
                role="assistant",
                content="Legacy guest grounded answer [1].",
            )
            db.add_all([guest_msg, guest_asst_msg])
            db.flush()
            guest_citation = Citation(
                message_id=guest_asst_msg.id,
                chunk_id=guest_chunk.chunk_id,
                doc_id=guest_doc.doc_id,
                page=1,
                citation_number=1,
            )
            db.add(guest_citation)
            db.commit()
            guest_user_id = guest.id
            guest_convo_id = str(guest_convo.id)
            guest_msg_id = str(guest_msg.id)
            guest_asst_msg_id = str(guest_asst_msg.id)
            guest_citation_id = str(guest_citation.id)

        alice_client = self._make_client(auth_headers=self.headers_a)
        bob_client = self._make_client(auth_headers=self.headers_b)

        alice_convo_id = alice_client.post("/conversations", json={"title": "Alice Secret"}).json()["id"]
        alice_turn = alice_client.post(
            f"/conversations/{alice_convo_id}/messages",
            json={"role": "user", "content": "Alice message", "user_id": str(self.user_b.id)},
        )
        self.assertEqual(alice_turn.status_code, 201)
        alice_msg_id = alice_turn.json()["user_message"]["id"]

        # Bob and Alice cannot see each other's or legacy guest conversations/messages.
        for other_client, target_cid, target_mid in (
            (bob_client, alice_convo_id, alice_msg_id),
            (alice_client, guest_convo_id, guest_msg_id),
            (bob_client, guest_convo_id, guest_msg_id),
        ):
            self.assertEqual(other_client.get(f"/conversations/{target_cid}").status_code, 404)
            self.assertEqual(other_client.get(f"/conversations/{target_cid}/messages").status_code, 404)
            self.assertEqual(other_client.get(f"/conversations/{target_cid}/messages/{target_mid}").status_code, 404)
            self.assertEqual(
                other_client.post(
                    f"/conversations/{target_cid}/messages",
                    json={"role": "user", "content": "Hijack"},
                ).status_code,
                404,
            )
            self.assertEqual(other_client.delete(f"/conversations/{target_cid}").status_code, 404)

        self.assertEqual(bob_client.get("/conversations").json()["total"], 0)
        self.assertEqual(alice_client.get("/conversations").json()["total"], 1)
        self.assertEqual(alice_client.get(f"/conversations/{alice_convo_id}").status_code, 200)

        # Legacy guest records remain completely intact in PostgreSQL/DB.
        with self.SessionFactory() as db:
            kept_convo = db.get(Conversation, uuid.UUID(guest_convo_id))
            kept_msg = db.get(Message, uuid.UUID(guest_msg_id))
            kept_asst_msg = db.get(Message, uuid.UUID(guest_asst_msg_id))
            kept_citation = db.get(Citation, uuid.UUID(guest_citation_id))
            self.assertIsNotNone(kept_convo)
            self.assertIsNotNone(kept_msg)
            self.assertIsNotNone(kept_asst_msg)
            self.assertIsNotNone(kept_citation)
            assert kept_convo is not None
            assert kept_msg is not None
            assert kept_asst_msg is not None
            assert kept_citation is not None
            self.assertEqual(kept_convo.user_id, guest_user_id)
            self.assertEqual(kept_convo.title, "Legacy Guest Thread")
            self.assertEqual(kept_msg.conversation_id, kept_convo.id)
            self.assertEqual(kept_asst_msg.conversation_id, kept_convo.id)
            self.assertEqual(kept_citation.id, uuid.UUID(guest_citation_id))
            self.assertEqual(kept_citation.message_id, kept_asst_msg.id)
            self.assertEqual(kept_citation.message.conversation_id, kept_convo.id)
            self.assertEqual(kept_citation.chunk_id, guest_chunk_id)
            self.assertEqual(kept_citation.doc_id, "guest_legacy_ref")
            self.assertEqual(kept_citation.page, 1)
            self.assertEqual(kept_citation.citation_number, 1)

    def test_database_error_rolls_back_and_returns_503(self) -> None:
        app = create_app()
        fake_session = self.SessionFactory()

        def _failing_db():
            try:
                yield fake_session
            except Exception:
                fake_session.rollback()
                raise

        app.dependency_overrides[get_db] = _failing_db
        app.dependency_overrides[get_settings] = lambda: self.settings
        client = TestClient(app, headers=self.headers_a)

        try:
            with patch.object(
                fake_session,
                "commit",
                side_effect=OperationalError("stmt", {}, Exception("db down")),
            ):
                with patch.object(fake_session, "rollback", wraps=fake_session.rollback) as spy_rb:
                    resp = client.post("/conversations", json={"title": "Should Fail"})
                    self.assertEqual(resp.status_code, 503)
                    self.assertGreaterEqual(spy_rb.call_count, 1)
        finally:
            fake_session.close()

    def test_openapi_includes_conversations_and_preserves_existing_endpoints(self) -> None:
        client = self._make_client()
        paths = client.get("/openapi.json").json()["paths"]
        for expected_path in (
            "/health",
            "/chat",
            "/documents",
            "/documents/{doc_id}",
            "/documents/{doc_id}/status",
            "/conversations",
            "/conversations/{conversation_id}",
            "/conversations/{conversation_id}/messages",
            "/conversations/{conversation_id}/messages/{message_id}",
        ):
            self.assertIn(expected_path, paths)

    def test_legacy_missing_chunk_citation_handled_safely_and_no_n_plus_one_queries(self) -> None:
        client = self._make_client()
        convo_one = client.post("/conversations", json={"title": "1 Citation"}).json()["id"]
        convo_many = client.post("/conversations", json={"title": "5 Citations"}).json()["id"]
        convo_legacy = client.post("/conversations", json={"title": "Legacy Orphan"}).json()["id"]

        with self.SessionFactory() as db:
            doc = Document(
                user_id=None,
                is_shared=True,
                doc_id="colbert",
                title="ColBERT: Efficient Passage Search",
                filename="colbert.pdf",
                file_path="backend/data/papers/colbert.pdf",
                page_count=10,
                status="completed",
            )
            db.add(doc)
            db.flush()
            chunks = [
                DocumentChunk(
                    chunk_id=f"colbert_p000{i + 1}_c0000_aaaa000{i}",
                    document_id=doc.id,
                    doc_id="colbert",
                    page=i + 1,
                    text=f"Exact chunk passage number {i + 1} from ColBERT.",
                )
                for i in range(5)
            ]
            db.add_all(chunks)
            db.flush()

            m_one = Message(
                conversation_id=uuid.UUID(convo_one),
                role="assistant",
                content="Answer with one citation [1].",
            )
            m_many = Message(
                conversation_id=uuid.UUID(convo_many),
                role="assistant",
                content="Answer with five citations [1][2][3][4][5].",
            )
            db.add_all([m_one, m_many])
            db.flush()

            db.add(
                Citation(
                    message_id=m_one.id,
                    chunk_id=chunks[0].chunk_id,
                    doc_id="colbert",
                    page=1,
                    citation_number=1,
                )
            )
            for idx, ch in enumerate(chunks, start=1):
                db.add(
                    Citation(
                        message_id=m_many.id,
                        chunk_id=ch.chunk_id,
                        doc_id="colbert",
                        page=idx,
                        citation_number=idx,
                    )
                )
            db.commit()
            m_many_id = m_many.id

        # 1. Verify constant SQL query count between 1 citation and 5 citations (no N+1).
        select_counts: list[int] = []
        active_counting = {"enabled": False, "count": 0}

        def _count_selects(_conn, _cursor, statement, _params, _context, _executemany) -> None:
            if active_counting["enabled"] and statement.lstrip().upper().startswith("SELECT"):
                active_counting["count"] += 1

        event.listen(self.engine, "before_cursor_execute", _count_selects)
        try:
            for path in (
                f"/conversations/{convo_one}/messages",
                f"/conversations/{convo_many}/messages",
                f"/conversations/{convo_many}/messages/{m_many_id}",
            ):
                active_counting["count"] = 0
                active_counting["enabled"] = True
                resp = client.get(path)
                active_counting["enabled"] = False
                self.assertEqual(resp.status_code, 200)
                select_counts.append(active_counting["count"])
        finally:
            event.remove(self.engine, "before_cursor_execute", _count_selects)

        # Scaling from 1 to 5 citations emits zero extra queries; single-message lookup omits pagination COUNT(*).
        self.assertEqual(select_counts[0], select_counts[1])
        self.assertEqual(select_counts[2], select_counts[1] - 1)

        many_cits = client.get(f"/conversations/{convo_many}/messages/{m_many_id}").json()["citations"]
        self.assertEqual(len(many_cits), 5)
        self.assertEqual(
            [c["excerpt"] for c in many_cits],
            [f"Exact chunk passage number {i + 1} from ColBERT." for i in range(5)],
        )

        # 2. Legacy orphaned citation (chunk_id missing in document_chunks) returns excerpt=None cleanly.
        m_legacy_id = uuid.uuid4()
        c_legacy_id = uuid.uuid4()
        now_ts = datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc)
        with self.engine.begin() as conn:
            conn.execute(text("PRAGMA foreign_keys=OFF"))
            conn.execute(
                text(
                    "INSERT INTO messages (id, conversation_id, role, content, created_at) "
                    "VALUES (:id, :cid, 'assistant', 'Legacy citation [1].', :ts)"
                ),
                {"id": m_legacy_id.hex, "cid": uuid.UUID(convo_legacy).hex, "ts": now_ts},
            )
            conn.execute(
                text(
                    "INSERT INTO citations (id, message_id, chunk_id, doc_id, page, citation_number, created_at) "
                    "VALUES (:id, :mid, 'missing_legacy_chunk', 'legacy_doc', 4, 1, :ts)"
                ),
                {"id": c_legacy_id.hex, "mid": m_legacy_id.hex, "ts": now_ts},
            )
            conn.execute(text("PRAGMA foreign_keys=ON"))

        leg_hist = client.get(f"/conversations/{convo_legacy}/messages")
        self.assertEqual(leg_hist.status_code, 200)
        leg_cit = leg_hist.json()["items"][0]["citations"][0]
        self.assertIsNone(leg_cit["excerpt"])
        self.assertEqual(leg_cit["doc_id"], "legacy_doc")
        self.assertEqual(leg_cit["document_title"], "legacy_doc")
        self.assertEqual(leg_cit["page"], 4)

        leg_single = client.get(f"/conversations/{convo_legacy}/messages/{m_legacy_id}")
        self.assertEqual(leg_single.status_code, 200)
        self.assertIsNone(leg_single.json()["citations"][0]["excerpt"])

        # Direct ORM unit check when cit.chunk is None
        detached_msg = Message(
            id=uuid.uuid4(),
            conversation_id=uuid.UUID(convo_legacy),
            role="assistant",
            content="Detached [1].",
            created_at=now_ts,
        )
        detached_cit = Citation(
            id=uuid.uuid4(),
            message_id=detached_msg.id,
            chunk_id="missing_detached",
            doc_id="detached_doc",
            page=2,
            citation_number=1,
            created_at=now_ts,
        )
        detached_cit.chunk = None  # type: ignore[assignment]
        detached_msg.citations = [detached_cit]
        with self.SessionFactory() as db:
            serialized = _serialize_message(detached_msg, db=db, user_id=self.user_a.id)
            self.assertIsNone(serialized["citations"][0]["excerpt"])
            self.assertEqual(serialized["citations"][0]["document_title"], "detached_doc")
            with self.assertRaises(MissingTenantContextError):
                _serialize_message(detached_msg, db=db, user_id=None)

    def test_database_error_sanitized_across_services_and_logged_server_side(self) -> None:
        client = self._make_client()
        cid = uuid.UUID(client.post("/conversations", json={"title": "Err Test"}).json()["id"])
        raw_secret_err = "FATAL: password authentication failed for postgresql://dbuser:s3cr3t@host/db"

        with self.SessionFactory() as db:
            orig_execute = Session.execute

            def _boom_execute(self_sess, statement, *args, **kwargs):
                sql_str = str(statement)
                if "conversations" in sql_str and "messages" not in sql_str:
                    raise OperationalError("SELECT * FROM conversations", {}, Exception(raw_secret_err))
                return orig_execute(self_sess, statement, *args, **kwargs)

            svc_logger = logging.getLogger("app.services.conversations")
            prev_disabled = svc_logger.disabled
            svc_logger.disabled = False
            try:
                with self.assertLogs("app.services.conversations", level="ERROR") as log_ctx:
                    with patch.object(Session, "execute", autospec=True, side_effect=_boom_execute):
                        resp = client.get("/conversations")
                        with self.assertRaises(ConversationDatabaseError) as exc_ctx:
                            list_conversations(db, user_id=self.user_a.id)
            finally:
                svc_logger.disabled = prev_disabled

            self.assertEqual(resp.status_code, 503)
            self.assertEqual(resp.json()["detail"], "Failed to list conversations.")
            self.assertEqual(str(exc_ctx.exception), "Conversation database service is unavailable.")
            self.assertNotIn("postgresql://", resp.text)
            self.assertNotIn("s3cr3t", resp.text)
            self.assertNotIn("SELECT * FROM conversations", resp.text)
            self.assertNotIn("s3cr3t", str(exc_ctx.exception))
            self.assertTrue(any("Database failure" in rec for rec in log_ctx.output))
            self.assertIsNotNone(cid)

    def test_tenant_uuid_validation_across_all_conversation_helpers_before_db_queries(self) -> None:
        client = self._make_client()
        cid = uuid.UUID(client.post("/conversations", json={"title": "UUID Guard"}).json()["id"])
        saved_msg = client.post(
            f"/conversations/{cid}/messages",
            json={"role": "user", "content": "Hello", "client_message_id": "uuid-guard-1"},
        )
        # Stub agent abstains or fails gracefully if not triggered; seed message via service instead.
        with self.SessionFactory() as db:
            seeded = create_user_message(
                db,
                conversation_id=cid,
                user_id=str(self.user_a.id),
                role="user",
                content="Valid string UUID accepted",
                client_message_id="uuid-guard-msg",
            )
            mid = seeded["id"]

            query_count = 0

            def _count_queries(*_args):
                nonlocal query_count
                query_count += 1

            event.listen(self.engine, "before_cursor_execute", _count_queries)
            try:
                bad_ids: tuple[object, ...] = (None, "", "   ", "not-a-uuid", True, 12345)
                for bad_id in bad_ids:
                    query_count = 0
                    with self.assertRaises(MissingTenantContextError):
                        _get_owned_conversation(db, conversation_id=cid, user_id=bad_id)  # type: ignore[arg-type]
                    with self.assertRaises(MissingTenantContextError):
                        create_conversation(db, user_id=bad_id, title="Bad")  # type: ignore[arg-type]
                    with self.assertRaises(MissingTenantContextError):
                        list_conversations(db, user_id=bad_id)  # type: ignore[arg-type]
                    with self.assertRaises(MissingTenantContextError):
                        get_conversation_details(db, conversation_id=cid, user_id=bad_id)  # type: ignore[arg-type]
                    with self.assertRaises(MissingTenantContextError):
                        delete_conversation(db, conversation_id=cid, user_id=bad_id)  # type: ignore[arg-type]
                    with self.assertRaises(MissingTenantContextError):
                        list_conversation_messages(db, conversation_id=cid, user_id=bad_id)  # type: ignore[arg-type]
                    with self.assertRaises(MissingTenantContextError):
                        get_conversation_message(db, conversation_id=cid, message_id=mid, user_id=bad_id)  # type: ignore[arg-type]
                    with self.assertRaises(MissingTenantContextError):
                        create_user_message(db, conversation_id=cid, user_id=bad_id, role="user", content="x")  # type: ignore[arg-type]
                    with self.assertRaises(MissingTenantContextError):
                        generate_conversation_turn(
                            db,
                            conversation_id=cid,
                            user_id=bad_id,  # type: ignore[arg-type]
                            role="user",
                            content="x",
                            dispatcher=_StubDispatcher(),
                            grader=_StubGrader(),
                            rewriter=_StubRewriter(),
                            llm=_StubLLM(),
                            verifier=CitationVerifier(),
                        )
                    with self.assertRaises(MissingTenantContextError):
                        _find_message_by_client_id(
                            db,
                            conversation_id=cid,
                            user_id=bad_id,  # type: ignore[arg-type]
                            client_message_id="uuid-guard-msg",
                        )
                    self.assertEqual(query_count, 0, f"DB query executed for invalid user_id={bad_id!r}")
            finally:
                event.remove(self.engine, "before_cursor_execute", _count_queries)

            # Valid string UUID form succeeds for owned records; cross-user UUID raises not-found.
            self.assertEqual(
                get_conversation_details(db, conversation_id=cid, user_id=str(self.user_a.id))["id"],
                cid,
            )
            self.assertIsNotNone(saved_msg)

    def test_citation_excerpt_tenant_isolation_across_four_document_classes(self) -> None:
        client_a = self._make_client(auth_headers=self.headers_a)
        cid = uuid.UUID(client_a.post("/conversations", json={"title": "Excerpt Isolation"}).json()["id"])

        with self.SessionFactory() as db:
            doc_a = Document(
                user_id=self.user_a.id,
                is_shared=False,
                doc_id="user_a_private",
                title="Alice Private Paper",
                filename="alice.pdf",
                file_path="backend/data/uploads/alice.pdf",
                page_count=3,
                status="completed",
            )
            doc_shared = Document(
                user_id=None,
                is_shared=True,
                doc_id="shared_bench",
                title="Shared Benchmark Paper",
                filename="shared.pdf",
                file_path="backend/data/papers/shared.pdf",
                page_count=5,
                status="completed",
            )
            doc_b = Document(
                user_id=self.user_b.id,
                is_shared=False,
                doc_id="user_b_private",
                title="Bob Secret Paper",
                filename="bob.pdf",
                file_path="backend/data/uploads/bob.pdf",
                page_count=4,
                status="completed",
            )
            doc_legacy_unowned = Document(
                user_id=None,
                is_shared=False,
                doc_id="legacy_unowned_private",
                title="Legacy Unowned Private Paper",
                filename="legacy.pdf",
                file_path="backend/data/uploads/legacy.pdf",
                page_count=2,
                status="completed",
            )
            db.add_all([doc_a, doc_shared, doc_b, doc_legacy_unowned])
            db.flush()

            ch_a = DocumentChunk(
                chunk_id="chunk_a_priv",
                document_id=doc_a.id,
                doc_id=doc_a.doc_id,
                page=1,
                text="Alice private supporting excerpt.",
            )
            ch_shared = DocumentChunk(
                chunk_id="chunk_shared_bench",
                document_id=doc_shared.id,
                doc_id=doc_shared.doc_id,
                page=2,
                text="Shared benchmark supporting excerpt.",
            )
            ch_b = DocumentChunk(
                chunk_id="chunk_b_priv",
                document_id=doc_b.id,
                doc_id=doc_b.doc_id,
                page=3,
                text="SECRET BOB PRIVATE EXCERPT MUST NOT LEAK.",
            )
            ch_legacy = DocumentChunk(
                chunk_id="chunk_legacy_unowned",
                document_id=doc_legacy_unowned.id,
                doc_id=doc_legacy_unowned.doc_id,
                page=4,
                text="LEGACY UNOWNED PRIVATE EXCERPT MUST NOT LEAK.",
            )
            db.add_all([ch_a, ch_shared, ch_b, ch_legacy])
            db.flush()

            u_ts = datetime(2026, 12, 31, 12, 0, 0, tzinfo=timezone.utc)
            a_ts = datetime(2026, 12, 31, 12, 0, 1, tzinfo=timezone.utc)
            u_msg = Message(
                conversation_id=cid,
                role="user",
                content="Check all four citations",
                client_message_id="isolation-replay-id",
                created_at=u_ts,
            )
            a_msg = Message(
                conversation_id=cid,
                role="assistant",
                content="Answer [1][2][3][4].",
                created_at=a_ts,
            )
            db.add_all([u_msg, a_msg])
            db.flush()
            db.add_all(
                [
                    Citation(message_id=a_msg.id, chunk_id=ch_a.chunk_id, doc_id=doc_a.doc_id, page=1, citation_number=1),
                    Citation(message_id=a_msg.id, chunk_id=ch_shared.chunk_id, doc_id=doc_shared.doc_id, page=2, citation_number=2),
                    Citation(message_id=a_msg.id, chunk_id=ch_b.chunk_id, doc_id=doc_b.doc_id, page=3, citation_number=3),
                    Citation(message_id=a_msg.id, chunk_id=ch_legacy.chunk_id, doc_id=doc_legacy_unowned.doc_id, page=4, citation_number=4),
                ]
            )
            db.commit()
            a_msg_id = a_msg.id

        def _assert_four_citations(cits: list[dict]) -> None:
            self.assertEqual([c["citation_number"] for c in cits], [1, 2, 3, 4])
            self.assertEqual([c["page"] for c in cits], [1, 2, 3, 4])
            # 1. Own private doc -> visible
            self.assertEqual(cits[0]["document_title"], "Alice Private Paper")
            self.assertEqual(cits[0]["excerpt"], "Alice private supporting excerpt.")
            # 2. Shared benchmark -> visible
            self.assertEqual(cits[1]["document_title"], "Shared Benchmark Paper")
            self.assertEqual(cits[1]["excerpt"], "Shared benchmark supporting excerpt.")
            # 3. User B private doc -> redacted
            self.assertEqual(cits[2]["doc_id"], "user_b_private")
            self.assertEqual(cits[2]["document_title"], "user_b_private")
            self.assertIsNone(cits[2]["excerpt"])
            # 4. Legacy unowned private doc -> redacted
            self.assertEqual(cits[3]["doc_id"], "legacy_unowned_private")
            self.assertEqual(cits[3]["document_title"], "legacy_unowned_private")
            self.assertIsNone(cits[3]["excerpt"])

        # List endpoint
        list_resp = client_a.get(f"/conversations/{cid}/messages")
        self.assertEqual(list_resp.status_code, 200)
        asst_items = [m for m in list_resp.json()["items"] if m["role"] == "assistant"]
        _assert_four_citations(asst_items[0]["citations"])

        # Single message endpoint + helper + replay paths
        with self.SessionFactory() as db:
            single = get_conversation_message(
                db,
                conversation_id=cid,
                message_id=a_msg_id,
                user_id=self.user_a.id,
            )
            _assert_four_citations(single["citations"])

            found_u = _find_message_by_client_id(
                db,
                conversation_id=cid,
                user_id=self.user_a.id,
                client_message_id="isolation-replay-id",
            )
            self.assertIsNotNone(found_u)
            self.assertIsNone(
                _find_message_by_client_id(
                    db,
                    conversation_id=cid,
                    user_id=self.user_b.id,
                    client_message_id="isolation-replay-id",
                )
            )
            accessible_map = _load_accessible_excerpts_by_chunk_id(
                db,
                chunk_ids=["chunk_a_priv", "chunk_shared_bench", "chunk_b_priv", "chunk_legacy_unowned"],
                user_id=self.user_a.id,
            )
            self.assertEqual(set(accessible_map.keys()), {"chunk_a_priv", "chunk_shared_bench"})
            with self.assertRaises(MissingTenantContextError):
                _load_accessible_excerpts_by_chunk_id(
                    db,
                    chunk_ids=["chunk_a_priv"],
                    user_id=None,  # type: ignore[arg-type]
                )

            replay_turn = generate_conversation_turn(
                db,
                conversation_id=cid,
                user_id=self.user_a.id,
                role="user",
                content="Check all four citations",
                client_message_id="isolation-replay-id",
                dispatcher=_StubDispatcher(),
                grader=_StubGrader(),
                rewriter=_StubRewriter(),
                llm=_StubLLM(),
                verifier=CitationVerifier(),
            )
            _assert_four_citations(replay_turn["citations"])
            _assert_four_citations(replay_turn["assistant_message"]["citations"])

    def test_post_commit_excerpt_failure_replays_persisted_turn_without_duplicates(self) -> None:
        chunk_id = "attention_p0001_c0000_9999aaaa0000"
        doc_id = "attention_is_all_you_need"
        doc_title = "Attention Is All You Need"
        chunk_text = "Scaled dot-product attention computes attention weights."

        class _CountingDispatcher:
            def __init__(self) -> None:
                self.calls = 0

            def retrieve(self, **_kwargs):
                self.calls += 1
                return [
                    RetrievedPassage(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        document_title=doc_title,
                        page=1,
                        text=chunk_text,
                        score=0.95,
                    )
                ]

        class _CountingGrader(BaseEvidenceGrader):
            def __init__(self) -> None:
                self.calls = 0

            def grade(self, question: str, passages):
                self.calls += 1
                return EvidenceGradingResult(
                    grade="sufficient",
                    reason="Passage directly supports the answer.",
                    relevant_chunk_ids=[chunk_id],
                )

        class _CountingRewriter(BaseQueryRewriter):
            def __init__(self) -> None:
                self.calls = 0

            def rewrite(self, original_question: str, current_query: str, query_history, grade_reason: str) -> str:
                self.calls += 1
                return f"{current_query} rewritten"

        class _CountingLLM(BaseLLM):
            def __init__(self) -> None:
                self.calls = 0

            def generate_answer(self, question: str, passages) -> str:
                self.calls += 1
                return "Scaled dot-product attention computes attention weights [1]."

        client = self._make_client(auth_headers=self.headers_a)
        cid = uuid.UUID(client.post("/conversations", json={"title": "Post-Commit Replay"}).json()["id"])

        with self.SessionFactory() as db:
            doc = Document(
                user_id=None,
                is_shared=True,
                doc_id=doc_id,
                title=doc_title,
                filename="attention.pdf",
                file_path="backend/data/papers/attention.pdf",
                page_count=15,
                status="completed",
            )
            db.add(doc)
            db.flush()
            db.add(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=doc.id,
                    doc_id=doc_id,
                    page=1,
                    text=chunk_text,
                )
            )
            db.commit()

        dispatcher = _CountingDispatcher()
        grader = _CountingGrader()
        rewriter = _CountingRewriter()
        llm = _CountingLLM()
        verifier = CitationVerifier()
        client_msg_id = f"post-commit-replay-{uuid.uuid4()}"

        def _fail_after_commit(db_sess, *, chunk_ids, user_id):
            # Verify persistence already committed before excerpt loading runs.
            with self.SessionFactory() as probe_db:
                committed_msgs = (
                    probe_db.execute(
                        select(Message)
                        .where(Message.conversation_id == cid)
                        .order_by(Message.created_at.asc(), Message.id.asc())
                    )
                    .scalars()
                    .all()
                )
                self.assertEqual([m.role for m in committed_msgs], ["user", "assistant"])
                committed_cits = (
                    probe_db.execute(
                        select(Citation).where(Citation.message_id == committed_msgs[1].id)
                    )
                    .scalars()
                    .all()
                )
                self.assertEqual(len(committed_cits), 1)
                self.assertEqual(committed_cits[0].chunk_id, chunk_id)
            raise ConversationDatabaseError("Conversation database service is unavailable.")

        with self.SessionFactory() as db:
            with patch(
                "app.services.conversations._load_accessible_excerpts_by_chunk_id",
                side_effect=_fail_after_commit,
            ) as mock_loader:
                with self.assertRaises(ConversationDatabaseError):
                    generate_conversation_turn(
                        db,
                        conversation_id=cid,
                        user_id=self.user_a.id,
                        role="user",
                        content="How does scaled dot-product attention work?",
                        client_message_id=client_msg_id,
                        dispatcher=dispatcher,
                        grader=grader,
                        rewriter=rewriter,
                        llm=llm,
                        verifier=verifier,
                    )
                self.assertEqual(mock_loader.call_count, 1)

        self.assertEqual(dispatcher.calls, 1)
        self.assertEqual(grader.calls, 1)
        self.assertEqual(rewriter.calls, 0)
        self.assertEqual(llm.calls, 1)

        with self.SessionFactory() as db:
            msgs_before = (
                db.execute(
                    select(Message)
                    .where(Message.conversation_id == cid)
                    .order_by(Message.created_at.asc(), Message.id.asc())
                )
                .scalars()
                .all()
            )
            self.assertEqual([m.role for m in msgs_before], ["user", "assistant"])
            user_msg_id = msgs_before[0].id
            asst_msg_id = msgs_before[1].id
            cits_before = (
                db.execute(
                    select(Citation).where(Citation.message_id == asst_msg_id)
                )
                .scalars()
                .all()
            )
            self.assertEqual(len(cits_before), 1)
            cit_id = cits_before[0].id

        # Patch is now restored; retry with the same conversation_id, user_id, and client_message_id.
        with self.SessionFactory() as db:
            replayed = generate_conversation_turn(
                db,
                conversation_id=cid,
                user_id=self.user_a.id,
                role="user",
                content="How does scaled dot-product attention work?",
                client_message_id=client_msg_id,
                dispatcher=dispatcher,
                grader=grader,
                rewriter=rewriter,
                llm=llm,
                verifier=verifier,
            )

        self.assertEqual(replayed["conversation_id"], cid)
        self.assertEqual(replayed["user_message"]["id"], user_msg_id)
        self.assertEqual(replayed["assistant_message"]["id"], asst_msg_id)
        self.assertEqual(
            replayed["assistant_message"]["content"],
            "Scaled dot-product attention computes attention weights [1].",
        )
        self.assertEqual(len(replayed["citations"]), 1)
        self.assertEqual(replayed["citations"][0]["id"], cit_id)
        self.assertEqual(replayed["citations"][0]["chunk_id"], chunk_id)
        self.assertEqual(replayed["citations"][0]["doc_id"], doc_id)
        self.assertEqual(replayed["citations"][0]["document_title"], doc_title)
        self.assertEqual(replayed["citations"][0]["page"], 1)
        self.assertEqual(replayed["citations"][0]["citation_number"], 1)
        self.assertEqual(replayed["citations"][0]["excerpt"], chunk_text)
        self.assertEqual(replayed["assistant_message"]["citations"], replayed["citations"])
        self.assertEqual(replayed["retrieval_attempts"], 0)
        self.assertEqual(replayed["retry_count"], 0)

        # Retry did not invoke any agent component again.
        self.assertEqual(dispatcher.calls, 1)
        self.assertEqual(grader.calls, 1)
        self.assertEqual(rewriter.calls, 0)
        self.assertEqual(llm.calls, 1)

        with self.SessionFactory() as db:
            msgs_after = (
                db.execute(
                    select(Message)
                    .where(Message.conversation_id == cid)
                    .order_by(Message.created_at.asc(), Message.id.asc())
                )
                .scalars()
                .all()
            )
            self.assertEqual([m.id for m in msgs_after], [user_msg_id, asst_msg_id])
            cits_after = (
                db.execute(
                    select(Citation).where(Citation.message_id == asst_msg_id)
                )
                .scalars()
                .all()
            )
            self.assertEqual([c.id for c in cits_after], [cit_id])


if __name__ == "__main__":
    unittest.main()
