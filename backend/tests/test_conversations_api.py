"""Focused Stage 4 API tests for Conversation and Message Management endpoints."""

from __future__ import annotations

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
    get_current_user,
    get_evidence_grader,
    get_llm,
    get_query_rewriter,
    get_retrieval_dispatcher,
)
from app.citations.verifier import CitationVerifier  # noqa: E402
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
from app.services.conversations import (  # noqa: E402
    GUEST_USER_EMAIL,
    _serialize_message,
    create_user_message,
    get_or_create_guest_user,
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
    """Verify guest user, conversation CRUD, message history, isolation, and rollbacks."""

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

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _make_client(self, *, active_user_id: uuid.UUID | None = None) -> TestClient:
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
        app.dependency_overrides[get_retrieval_dispatcher] = lambda: _StubDispatcher()
        app.dependency_overrides[get_evidence_grader] = lambda: _StubGrader()
        app.dependency_overrides[get_query_rewriter] = lambda: _StubRewriter()
        app.dependency_overrides[get_llm] = lambda: _StubLLM()
        app.dependency_overrides[get_citation_verifier] = lambda: CitationVerifier()
        if active_user_id is not None:
            def _override_user():
                with self.SessionFactory() as db:
                    return db.get(User, active_user_id)

            app.dependency_overrides[get_current_user] = _override_user

        return TestClient(app)

    def test_guest_user_created_once_and_reused_across_requests(self) -> None:
        client = self._make_client()

        r1 = client.post("/conversations")
        self.assertEqual(r1.status_code, 201)
        c1 = r1.json()
        self.assertEqual(c1["title"], "New Conversation")
        self.assertEqual(c1["message_count"], 0)

        r2 = client.post("/conversations", json={"title": "RAG Study"})
        self.assertEqual(r2.status_code, 201)
        c2 = r2.json()
        self.assertEqual(c2["title"], "RAG Study")
        self.assertEqual(c2["user_id"], c1["user_id"])

        with self.SessionFactory() as db:
            users = db.execute(select(User)).scalars().all()
            self.assertEqual(len(users), 1)
            self.assertEqual(users[0].email, GUEST_USER_EMAIL)
            reused = get_or_create_guest_user(db)
            self.assertEqual(reused.id, users[0].id)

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
            guest = get_or_create_guest_user(db)
            for idx in range(3):
                saved = create_user_message(
                    db,
                    conversation_id=uuid.UUID(c_a),
                    user_id=guest.id,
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

    def test_user_scoping_prevents_accessing_another_users_conversation(self) -> None:
        with self.SessionFactory() as db:
            u1 = User(email="alice@retrieveiq.local", password_hash="pw1")
            u2 = User(email="bob@retrieveiq.local", password_hash="pw2")
            db.add_all([u1, u2])
            db.commit()
            u1_id, u2_id = u1.id, u2.id

        alice_client = self._make_client(active_user_id=u1_id)
        bob_client = self._make_client(active_user_id=u2_id)

        alice_convo_id = alice_client.post("/conversations", json={"title": "Alice Secret"}).json()["id"]
        alice_client.post(
            f"/conversations/{alice_convo_id}/messages",
            json={"role": "user", "content": "Alice message"},
        )

        # Bob cannot list, read, message, or delete Alice's conversation
        self.assertEqual(bob_client.get("/conversations").json()["total"], 0)
        self.assertEqual(bob_client.get(f"/conversations/{alice_convo_id}").status_code, 404)
        self.assertEqual(bob_client.get(f"/conversations/{alice_convo_id}/messages").status_code, 404)
        self.assertEqual(
            bob_client.post(
                f"/conversations/{alice_convo_id}/messages",
                json={"role": "user", "content": "Hijack"},
            ).status_code,
            404,
        )
        self.assertEqual(bob_client.delete(f"/conversations/{alice_convo_id}").status_code, 404)
        self.assertEqual(alice_client.get(f"/conversations/{alice_convo_id}").status_code, 200)

    def test_database_error_rolls_back_and_returns_503(self) -> None:
        app = create_app()
        fake_session = self.SessionFactory()
        fake_user = get_or_create_guest_user(fake_session)

        def _failing_db():
            try:
                yield fake_session
            except Exception:
                fake_session.rollback()
                raise

        app.dependency_overrides[get_db] = _failing_db
        app.dependency_overrides[get_current_user] = lambda: fake_user
        client = TestClient(app)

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
        serialized = _serialize_message(detached_msg)
        self.assertIsNone(serialized["citations"][0]["excerpt"])
        self.assertEqual(serialized["citations"][0]["document_title"], "detached_doc")


if __name__ == "__main__":
    unittest.main()
