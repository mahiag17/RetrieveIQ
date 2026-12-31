"""Stage 5 tests: conversation-based LangGraph agent responses and citation persistence."""

from __future__ import annotations

import logging
import secrets
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import event, select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.grader import BaseEvidenceGrader, EvidenceGradingResult, GradingError  # noqa: E402
from app.agent.graph import DEFAULT_ABSTENTION_ANSWER  # noqa: E402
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
from app.llm.base import BaseLLM, LLMConfigurationError, LLMError  # noqa: E402
from app.main import create_app  # noqa: E402
from app.retrieval.dense import RetrievedPassage  # noqa: E402
from app.retrieval.dispatcher import RetrievalDispatcherError  # noqa: E402


class _FakeDispatcher:
    def __init__(
        self,
        routes: Mapping[str, list[RetrievedPassage]] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.routes = dict(routes or {})
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        *,
        method: str,
        question: str,
        db_session: Any,
        user_id: Any = None,
        top_k: int = 5,
        candidate_k: int = 20,
        doc_id: str | None = None,
    ) -> list[RetrievedPassage]:
        self.calls.append(
            {
                "method": method,
                "question": question,
                "user_id": user_id,
                "top_k": top_k,
                "candidate_k": candidate_k,
                "doc_id": doc_id,
            }
        )
        if self.error is not None:
            raise self.error
        for key, items in self.routes.items():
            if key in question:
                return [dict(p) for p in items[:top_k]]  # type: ignore[misc]
        return []


class _FakeGrader(BaseEvidenceGrader):
    def __init__(
        self,
        decisions: Mapping[str, tuple[str, str, list[str]]] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.decisions = dict(decisions or {})
        self.error = error
        self.calls: list[tuple[str, list[str]]] = []

    def grade(self, question: str, passages: Sequence[RetrievedPassage]) -> EvidenceGradingResult:
        self.calls.append((question, [p["chunk_id"] for p in passages]))
        if self.error is not None:
            raise self.error
        if not passages:
            return EvidenceGradingResult(grade="insufficient", reason="Empty", relevant_chunk_ids=[])
        first_id = passages[0]["chunk_id"]
        if first_id in self.decisions:
            g, reason, rel_ids = self.decisions[first_id]
            return EvidenceGradingResult(
                grade=g,  # type: ignore[typeddict-item]
                reason=reason,
                relevant_chunk_ids=rel_ids,
            )
        return EvidenceGradingResult(
            grade="sufficient",
            reason="Direct answer supported.",
            relevant_chunk_ids=[p["chunk_id"] for p in passages],
        )


class _FakeRewriter(BaseQueryRewriter):
    def __init__(self, mapping: Mapping[str, str] | None = None) -> None:
        self.mapping = dict(mapping or {})
        self.calls: list[str] = []

    def rewrite(
        self,
        original_question: str,
        current_query: str,
        query_history: Sequence[str],
        grade_reason: str,
    ) -> str:
        self.calls.append(current_query)
        for key, target in self.mapping.items():
            if key in current_query:
                return target
        return f"{current_query} detailed explanation"


class _FakeLLM(BaseLLM):
    def __init__(
        self,
        answer: str = "",
        *,
        error: Exception | None = None,
    ) -> None:
        self.answer = answer
        self.error = error
        self.calls: list[tuple[str, int]] = []

    def generate_answer(
        self,
        question: str,
        passages: Sequence[RetrievedPassage],
    ) -> str:
        self.calls.append((question, len(passages)))
        if self.error is not None:
            raise self.error
        return self.answer


def _seed_chunks(session: Session) -> dict[str, RetrievedPassage]:
    doc_attn = Document(
        user_id=None,
        is_shared=True,
        doc_id="attention_is_all_you_need",
        title="Attention Is All You Need",
        filename="attention.pdf",
        file_path="backend/data/papers/attention.pdf",
        page_count=15,
        status="completed",
    )
    doc_lora = Document(
        user_id=None,
        is_shared=True,
        doc_id="lora",
        title="LoRA: Low-Rank Adaptation of Large Language Models",
        filename="lora.pdf",
        file_path="backend/data/papers/lora.pdf",
        page_count=18,
        status="completed",
    )
    session.add_all([doc_attn, doc_lora])
    session.flush()

    c1_id = "attention_is_all_you_need_p0003_c0000_1111aaaa2222"
    c2_id = "lora_p0004_c0001_3333bbbb4444"
    c3_id = "lora_p0006_c0002_5555cccc6666"

    session.add_all(
        [
            DocumentChunk(
                chunk_id=c1_id,
                document_id=doc_attn.id,
                doc_id="attention_is_all_you_need",
                page=3,
                text="Multi-head attention uses 8 parallel attention heads with d_k=64.",
            ),
            DocumentChunk(
                chunk_id=c2_id,
                document_id=doc_lora.id,
                doc_id="lora",
                page=4,
                text="LoRA freezes pre-trained weights and injects trainable rank matrices.",
            ),
            DocumentChunk(
                chunk_id=c3_id,
                document_id=doc_lora.id,
                doc_id="lora",
                page=6,
                text="LoRA achieves strong performance even with low rank r=4.",
            ),
        ]
    )
    session.commit()

    return {
        "attn": {
            "chunk_id": c1_id,
            "doc_id": "attention_is_all_you_need",
            "document_title": "Attention Is All You Need",
            "page": 3,
            "text": "Multi-head attention uses 8 parallel attention heads with d_k=64.",
            "score": 0.92,
        },
        "lora_intro": {
            "chunk_id": c2_id,
            "doc_id": "lora",
            "document_title": "LoRA: Low-Rank Adaptation of Large Language Models",
            "page": 4,
            "text": "LoRA freezes pre-trained weights and injects trainable rank matrices.",
            "score": 0.88,
        },
        "lora_rank": {
            "chunk_id": c3_id,
            "doc_id": "lora",
            "document_title": "LoRA: Low-Rank Adaptation of Large Language Models",
            "page": 6,
            "text": "LoRA achieves strong performance even with low rank r=4.",
            "score": 0.94,
        },
    }


class TestConversationAgentAPI(unittest.TestCase):
    """Verify Stage 5 agent execution, citation persistence, failures, and compatibility."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "stage5.db"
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
            self.passages = _seed_chunks(db)
            self.user_a = User(
                email="agent-alice@retrieveiq.local",
                password_hash=hash_password("AlicePass123!"),
                is_active=True,
                role="user",
                token_version=0,
            )
            self.user_b = User(
                email="agent-bob@retrieveiq.local",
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
        dispatcher: Any,
        grader: Any | None = None,
        rewriter: Any | None = None,
        llm: Any,
        verifier: CitationVerifier | None = None,
        auth_headers: dict[str, str] | None = None,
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
        app.dependency_overrides[get_retrieval_dispatcher] = lambda: dispatcher
        app.dependency_overrides[get_evidence_grader] = lambda: grader or _FakeGrader()
        app.dependency_overrides[get_query_rewriter] = lambda: rewriter or _FakeRewriter()
        app.dependency_overrides[get_llm] = lambda: llm
        app.dependency_overrides[get_citation_verifier] = (
            lambda: verifier or CitationVerifier()
        )
        return TestClient(app, headers=self.headers_a if auth_headers is None else auth_headers)

    def test_successful_agent_turn_persists_messages_and_numbered_citations(self) -> None:
        dispatcher = _FakeDispatcher(
            {"What is LoRA?": [self.passages["lora_intro"], self.passages["lora_rank"]]}
        )
        llm = _FakeLLM(
            answer="LoRA freezes pre-trained weights [1] and works well at low rank r=4 [2], ignoring [99]."
        )
        client = self._make_client(dispatcher=dispatcher, llm=llm)
        convo_id = client.post("/conversations", json={"title": "LoRA Study"}).json()["id"]

        resp = client.post(
            f"/conversations/{convo_id}/messages",
            json={"role": "user", "content": "What is LoRA?"},
        )
        self.assertEqual(resp.status_code, 201)
        data = resp.json()

        self.assertEqual(data["conversation_id"], convo_id)
        self.assertEqual(dispatcher.calls[0]["user_id"], self.user_a.id)
        self.assertEqual(data["user_message"]["role"], "user")
        self.assertEqual(data["user_message"]["content"], "What is LoRA?")
        self.assertEqual(data["assistant_message"]["role"], "assistant")
        self.assertNotIn("[99]", data["assistant_message"]["content"])
        self.assertIn("[1]", data["assistant_message"]["content"])
        self.assertIn("[2]", data["assistant_message"]["content"])
        self.assertFalse(data["abstained"])
        self.assertEqual(data["retry_count"], 0)
        self.assertEqual(data["retrieval_attempts"], 1)
        self.assertEqual(data["evidence_grade"], "sufficient")
        self.assertTrue(data["verification_is_valid"])

        self.assertEqual(len(data["citations"]), 2)
        self.assertEqual([c["citation_number"] for c in data["citations"]], [1, 2])
        self.assertEqual(
            set(data["citations"][0].keys()),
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
        self.assertEqual(data["citations"][0]["chunk_id"], self.passages["lora_intro"]["chunk_id"])
        self.assertEqual(data["citations"][0]["doc_id"], "lora")
        self.assertEqual(data["citations"][0]["page"], 4)
        self.assertEqual(data["citations"][0]["excerpt"], self.passages["lora_intro"]["text"])
        self.assertEqual(data["citations"][1]["page"], 6)
        self.assertEqual(
            data["citations"][1]["document_title"],
            "LoRA: Low-Rank Adaptation of Large Language Models",
        )
        self.assertEqual(data["citations"][1]["excerpt"], self.passages["lora_rank"]["text"])
        self.assertEqual(
            data["assistant_message"]["citations"],
            data["citations"],
        )

        # Verify persisted citations and excerpts returned identically by GET /messages & GET /messages/{id}
        hist = client.get(f"/conversations/{convo_id}/messages").json()
        self.assertEqual(hist["total"], 2)
        self.assertEqual([m["role"] for m in hist["items"]], ["user", "assistant"])
        self.assertEqual([c["citation_number"] for c in hist["items"][1]["citations"]], [1, 2])
        self.assertEqual(
            [c["excerpt"] for c in hist["items"][1]["citations"]],
            [self.passages["lora_intro"]["text"], self.passages["lora_rank"]["text"]],
        )

        # Verify POST /conversations/{id}/messages loads citation excerpts in a single batched IN query (no N+1).
        chunk_selects: list[str] = []
        recording = {"on": True}

        def _record_chunk_select(_conn, _cursor, statement, _params, _context, _executemany) -> None:
            if recording["on"] and "FROM document_chunks" in statement:
                chunk_selects.append(statement)

        event.listen(self.engine, "before_cursor_execute", _record_chunk_select)
        try:
            r_batch = client.post(
                f"/conversations/{convo_id}/messages",
                json={"role": "user", "content": "What is LoRA?"},
            )
            recording["on"] = False
        finally:
            event.remove(self.engine, "before_cursor_execute", _record_chunk_select)
        self.assertEqual(r_batch.status_code, 201)
        self.assertEqual(len(chunk_selects), 1)
        self.assertEqual(len(r_batch.json()["citations"]), 2)

        asst_id_str = data["assistant_message"]["id"]
        single = client.get(f"/conversations/{convo_id}/messages/{asst_id_str}")
        self.assertEqual(single.status_code, 200)
        self.assertEqual(
            [c["excerpt"] for c in single.json()["citations"]],
            [self.passages["lora_intro"]["text"], self.passages["lora_rank"]["text"]],
        )

        # Verify DB unique constraint blocks duplicate citation_number within same message
        asst_id = uuid.UUID(data["assistant_message"]["id"])
        with self.SessionFactory() as db:
            db.add(
                Citation(
                    message_id=asst_id,
                    chunk_id=self.passages["lora_intro"]["chunk_id"],
                    doc_id="lora",
                    page=4,
                    citation_number=1,
                )
            )
            with self.assertRaises(IntegrityError):
                db.commit()
            db.rollback()

    def test_query_rewrite_and_retry_recovery(self) -> None:
        p_attn = self.passages["attn"]
        p_lora = self.passages["lora_rank"]

        dispatcher = _FakeDispatcher(
            {
                "How small can rank r be?": [p_attn],  # irrelevant first hit
                "LoRA optimal rank r": [p_lora],      # recovered on rewrite
            }
        )
        grader = _FakeGrader(
            {
                p_attn["chunk_id"]: ("insufficient", "No LoRA rank details.", []),
                p_lora["chunk_id"]: ("sufficient", "Has rank r=4.", [p_lora["chunk_id"]]),
            }
        )
        rewriter = _FakeRewriter({"How small can rank r be?": "LoRA optimal rank r"})
        llm = _FakeLLM(answer="LoRA achieves strong results at rank r=4 [1].")
        client = self._make_client(
            dispatcher=dispatcher, grader=grader, rewriter=rewriter, llm=llm
        )
        convo_id = client.post("/conversations").json()["id"]

        resp = client.post(
            f"/conversations/{convo_id}/messages",
            json={"role": "user", "content": "How small can rank r be?"},
        )
        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self.assertEqual(data["retry_count"], 1)
        self.assertEqual(data["retrieval_attempts"], 2)
        self.assertEqual(len(data["citations"]), 1)
        self.assertEqual(data["citations"][0]["chunk_id"], p_lora["chunk_id"])

    def test_insufficient_evidence_abstains_cleanly_and_persists_zero_citations(self) -> None:
        dispatcher = _FakeDispatcher({})
        llm = _FakeLLM(answer="Should never be called")
        client = self._make_client(dispatcher=dispatcher, llm=llm)
        convo_id = client.post("/conversations").json()["id"]

        resp = client.post(
            f"/conversations/{convo_id}/messages",
            json={"role": "user", "content": "What was the weather on publication day?"},
        )
        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self.assertTrue(data["abstained"])
        self.assertEqual(data["citations"], [])
        self.assertEqual(data["assistant_message"]["content"], DEFAULT_ABSTENTION_ANSWER)
        self.assertEqual(llm.calls, [])

    def test_unverified_uncited_answer_is_rejected_and_never_persisted(self) -> None:
        dispatcher = _FakeDispatcher({"What is attention?": [self.passages["attn"]]})
        # LLM omits citations entirely -> CitationVerifier(fail_on_uncited=True) flags & rejects
        llm = _FakeLLM(answer="Attention uses 8 parallel heads without any citation.")
        client = self._make_client(dispatcher=dispatcher, llm=llm)
        convo_id = client.post("/conversations").json()["id"]

        resp = client.post(
            f"/conversations/{convo_id}/messages",
            json={"role": "user", "content": "What is attention?"},
        )
        self.assertEqual(resp.status_code, 502)

        # User message is preserved, ZERO assistant messages or citations saved!
        hist = client.get(f"/conversations/{convo_id}/messages").json()
        self.assertEqual(hist["total"], 1)
        self.assertEqual(hist["items"][0]["role"], "user")
        with self.SessionFactory() as db:
            self.assertEqual(db.execute(select(Citation)).all(), [])

    def test_conversation_history_isolation_and_bounded_context(self) -> None:
        dispatcher = _FakeDispatcher(
            {
                "What is LoRA?": [self.passages["lora_intro"]],
                "What rank did it use?": [self.passages["lora_rank"]],
                "What is attention?": [self.passages["attn"]],
            }
        )
        llm = _FakeLLM(answer="Supported fact from paper [1].")
        client = self._make_client(dispatcher=dispatcher, llm=llm)

        c_lora = client.post("/conversations", json={"title": "LoRA Thread"}).json()["id"]
        c_attn = client.post("/conversations", json={"title": "Attention Thread"}).json()["id"]

        client.post(f"/conversations/{c_attn}/messages", json={"role": "user", "content": "What is attention?"})
        client.post(f"/conversations/{c_lora}/messages", json={"role": "user", "content": "What is LoRA?"})
        client.post(f"/conversations/{c_lora}/messages", json={"role": "user", "content": "What rank did it use?"})

        # Last call on c_lora includes c_lora history ("What is LoRA?") and NEVER c_attn ("What is attention?")
        last_lora_query = dispatcher.calls[-1]["question"]
        self.assertIn("What is LoRA?", last_lora_query)
        self.assertIn("What rank did it use?", last_lora_query)
        self.assertNotIn("What is attention?", last_lora_query)

    def test_gemini_rate_limit_missing_key_and_retrieval_failures_preserve_user_message(self) -> None:
        p_attn = self.passages["attn"]

        # 1. Gemini 429 inside grader -> 503 (never masked as normal abstention!)
        client_429 = self._make_client(
            dispatcher=_FakeDispatcher({"Q1": [p_attn]}),
            grader=_FakeGrader(
                error=GradingError("Evidence grader LLM call failed: status=429")
            ),
            llm=_FakeLLM(),
        )
        cid_429 = client_429.post("/conversations").json()["id"]
        r429 = client_429.post(
            f"/conversations/{cid_429}/messages",
            json={"role": "user", "content": "Q1"},
        )
        self.assertEqual(r429.status_code, 503)
        self.assertNotIn("secret", r429.json()["detail"].lower())
        self.assertEqual(client_429.get(f"/conversations/{cid_429}/messages").json()["total"], 1)

        # 2. Missing GEMINI_API_KEY inside LLM -> 503
        client_nokey = self._make_client(
            dispatcher=_FakeDispatcher({"Q2": [p_attn]}),
            llm=_FakeLLM(error=LLMConfigurationError("API_KEY AIzaHiddenKey")),
        )
        cid_nk = client_nokey.post("/conversations").json()["id"]
        rnk = client_nokey.post(
            f"/conversations/{cid_nk}/messages",
            json={"role": "user", "content": "Q2"},
        )
        self.assertEqual(rnk.status_code, 503)
        self.assertNotIn("AIzaHiddenKey", rnk.json()["detail"])
        self.assertEqual(client_nokey.get(f"/conversations/{cid_nk}/messages").json()["total"], 1)

        # 3. Upstream non-temporary LLMError -> 502
        client_502 = self._make_client(
            dispatcher=_FakeDispatcher({"Q3": [p_attn]}),
            llm=_FakeLLM(error=LLMError("Malformed upstream payload")),
        )
        cid_502 = client_502.post("/conversations").json()["id"]
        r502 = client_502.post(
            f"/conversations/{cid_502}/messages",
            json={"role": "user", "content": "Q3"},
        )
        self.assertEqual(r502.status_code, 502)

        # 4. Retrieval backend outage -> 503
        client_ret = self._make_client(
            dispatcher=_FakeDispatcher(error=RetrievalDispatcherError("Qdrant down")),
            llm=_FakeLLM(),
        )
        cid_ret = client_ret.post("/conversations").json()["id"]
        rret = client_ret.post(
            f"/conversations/{cid_ret}/messages",
            json={"role": "user", "content": "Q4"},
        )
        self.assertEqual(rret.status_code, 503)

    def test_database_rollback_on_assistant_persistence_failure_leaves_no_partial_rows(self) -> None:
        app = create_app()
        session = self.SessionFactory()

        def _override_db():
            try:
                yield session
            except Exception:
                session.rollback()
                raise

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_settings] = lambda: self.settings
        app.dependency_overrides[get_retrieval_dispatcher] = lambda: _FakeDispatcher(
            {"What is attention?": [self.passages["attn"]]}
        )
        app.dependency_overrides[get_evidence_grader] = lambda: _FakeGrader()
        app.dependency_overrides[get_query_rewriter] = lambda: _FakeRewriter()
        app.dependency_overrides[get_llm] = lambda: _FakeLLM("Uses 8 attention heads [1].")
        app.dependency_overrides[get_citation_verifier] = lambda: CitationVerifier()
        client = TestClient(app, headers=self.headers_a)

        try:
            convo_id = client.post("/conversations").json()["id"]
            orig_commit = session.commit
            commit_count = {"n": 0}

            def fail_assistant_commit() -> None:
                commit_count["n"] += 1
                # Commit 1 saves user message; commit 2 saves assistant + citations -> fail commit 2!
                if commit_count["n"] == 2:
                    raise OperationalError("stmt", {}, Exception("simulated disk error"))
                orig_commit()

            with patch.object(session, "commit", side_effect=fail_assistant_commit):
                resp = client.post(
                    f"/conversations/{convo_id}/messages",
                    json={"role": "user", "content": "What is attention?"},
                )
                self.assertEqual(resp.status_code, 503)
        finally:
            session.close()

        # Verify ONLY user message exists (no assistant message, no partial citations)
        with self.SessionFactory() as verify_db:
            msgs = (
                verify_db.execute(
                    select(Message).where(Message.conversation_id == uuid.UUID(convo_id))
                )
                .scalars()
                .all()
            )
            self.assertEqual(len(msgs), 1)
            self.assertEqual(msgs[0].role, "user")
            self.assertEqual(verify_db.execute(select(Citation)).all(), [])

    def test_missing_conversation_and_invalid_inputs_and_chat_compat(self) -> None:
        client = self._make_client(dispatcher=_FakeDispatcher(), llm=_FakeLLM())
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(
            client.post(
                f"/conversations/{uuid.uuid4()}/messages",
                json={"role": "user", "content": "Hi"},
            ).status_code,
            404,
        )
        cid = client.post("/conversations").json()["id"]
        for bad in (
            {"role": "assistant", "content": "Spoof"},
            {"role": "user", "content": "   "},
            {"role": "user", "content": "Valid", "top_k": True},
            {"role": "user", "content": "Valid", "max_retries": 5},
            {"role": "user", "content": "Valid", "client_message_id": "   "},
        ):
            self.assertEqual(
                client.post(f"/conversations/{cid}/messages", json=bad).status_code,
                422,
            )

    def test_idempotent_retry_with_client_message_id_prevents_duplicates(self) -> None:
        """Verify retries after 503 or lost 201 reuse user row, while distinct IDs allow repeated text."""
        p_attn = self.passages["attn"]

        # 1. Simulate first attempt failing 503 in grader after user message commits,
        #    then retry with the SAME client_message_id succeeding.
        class _FailOnceGrader(BaseEvidenceGrader):
            def __init__(self) -> None:
                self.calls = 0

            def grade(self, question: str, passages: Sequence[RetrievedPassage]) -> EvidenceGradingResult:
                self.calls += 1
                if self.calls == 1:
                    raise GradingError("Evidence grader LLM call failed: status=503")
                return EvidenceGradingResult(
                    grade="sufficient",
                    reason="OK",
                    relevant_chunk_ids=[p["chunk_id"] for p in passages],
                )

        llm = _FakeLLM(answer="Self-attention connects all positions [1].")
        client = self._make_client(
            dispatcher=_FakeDispatcher({"What is self-attention?": [p_attn]}),
            grader=_FailOnceGrader(),
            llm=llm,
        )
        cid = client.post("/conversations", json={"title": "Idempotency Thread"}).json()["id"]

        first_resp = client.post(
            f"/conversations/{cid}/messages",
            json={
                "role": "user",
                "content": "What is self-attention?",
                "client_message_id": "cmsg-retry-1",
            },
        )
        self.assertEqual(first_resp.status_code, 503)

        retry_resp = client.post(
            f"/conversations/{cid}/messages",
            json={
                "role": "user",
                "content": "What is self-attention?",
                "client_message_id": "cmsg-retry-1",
            },
        )
        self.assertEqual(retry_resp.status_code, 201)
        self.assertEqual(len(llm.calls), 1)

        # Replay of completed turn with SAME client_message_id returns existing turn without calling LLM again.
        replay_resp = client.post(
            f"/conversations/{cid}/messages",
            json={
                "role": "user",
                "content": "What is self-attention?",
                "client_message_id": "cmsg-retry-1",
            },
        )
        self.assertEqual(replay_resp.status_code, 201)
        self.assertEqual(
            replay_resp.json()["assistant_message"]["id"],
            retry_resp.json()["assistant_message"]["id"],
        )
        self.assertEqual(len(llm.calls), 1)

        # Asking the SAME question text intentionally with a NEW client_message_id persists a new turn.
        second_ask = client.post(
            f"/conversations/{cid}/messages",
            json={
                "role": "user",
                "content": "What is self-attention?",
                "client_message_id": "cmsg-distinct-2",
            },
        )
        self.assertEqual(second_ask.status_code, 201)
        self.assertEqual(len(llm.calls), 2)

        hist = client.get(f"/conversations/{cid}/messages").json()
        self.assertEqual(hist["total"], 4)
        self.assertEqual([m["role"] for m in hist["items"]], ["user", "assistant", "user", "assistant"])

    def test_pre_commit_database_error_rolls_back_and_returns_503(self) -> None:
        """Verify SQLAlchemyError during prior_messages query rolls back and returns HTTP 503."""
        app = create_app()
        session = self.SessionFactory()

        def _override_db():
            try:
                yield session
            except Exception:
                session.rollback()
                raise

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_settings] = lambda: self.settings
        app.dependency_overrides[get_retrieval_dispatcher] = lambda: _FakeDispatcher({})
        app.dependency_overrides[get_evidence_grader] = lambda: _FakeGrader()
        app.dependency_overrides[get_query_rewriter] = lambda: _FakeRewriter()
        app.dependency_overrides[get_llm] = lambda: _FakeLLM()
        app.dependency_overrides[get_citation_verifier] = lambda: CitationVerifier()
        client = TestClient(app, headers=self.headers_a)

        try:
            convo_id = client.post("/conversations").json()["id"]
            orig_execute = session.execute
            calls = {"n": 0}

            def fail_prior_messages(stmt, *args, **kwargs):
                calls["n"] += 1
                if "ORDER BY messages.created_at DESC" in str(stmt):
                    raise OperationalError("stmt", {}, Exception("simulated connection drop"))
                return orig_execute(stmt, *args, **kwargs)

            with patch.object(session, "execute", side_effect=fail_prior_messages):
                with patch.object(session, "rollback", wraps=session.rollback) as mock_rb:
                    resp = client.post(
                        f"/conversations/{convo_id}/messages",
                        json={"role": "user", "content": "Trigger pre-commit failure"},
                    )
                    self.assertEqual(resp.status_code, 503)
                    mock_rb.assert_called()
        finally:
            session.close()

    def test_retry_message_id_supports_legacy_completed_and_invalid_targets(self) -> None:
        """Verify retry_message_id handles legacy NULL keys, client_id turns, completed replay, and rejections."""
        p_attn = self.passages["attn"]
        llm = _FakeLLM(answer="Recovered via retry_message_id [1].")
        client = self._make_client(
            dispatcher=_FakeDispatcher(
                {
                    "Legacy question": [p_attn],
                    "With client id": [p_attn],
                }
            ),
            llm=llm,
        )
        cid_1 = client.post("/conversations", json={"title": "Legacy Thread"}).json()["id"]
        cid_2 = client.post("/conversations", json={"title": "Other Thread"}).json()["id"]

        # Seed a legacy pre-migration unanswered user message (client_message_id = None)
        with self.SessionFactory() as db:
            legacy_user = Message(
                conversation_id=uuid.UUID(cid_1),
                role="user",
                content="Legacy question",
                client_message_id=None,
            )
            db.add(legacy_user)
            db.commit()
            db.refresh(legacy_user)
            legacy_id = str(legacy_user.id)

        # Retry legacy message by retry_message_id -> generates reply without duplicating user row
        retry_legacy = client.post(
            f"/conversations/{cid_1}/messages",
            json={
                "role": "user",
                "content": "Legacy question",
                "retry_message_id": legacy_id,
            },
        )
        self.assertEqual(retry_legacy.status_code, 201)
        self.assertEqual(retry_legacy.json()["user_message"]["id"], legacy_id)
        self.assertEqual(len(llm.calls), 1)
        asst_id = retry_legacy.json()["assistant_message"]["id"]

        # Retrying an already-completed message via retry_message_id returns existing turn without calling LLM
        replay_completed = client.post(
            f"/conversations/{cid_1}/messages",
            json={
                "role": "user",
                "content": "Legacy question",
                "retry_message_id": legacy_id,
            },
        )
        self.assertEqual(replay_completed.status_code, 201)
        self.assertEqual(replay_completed.json()["assistant_message"]["id"], asst_id)
        self.assertEqual(len(llm.calls), 1)

        # Reject assistant message ID -> 422
        bad_role = client.post(
            f"/conversations/{cid_1}/messages",
            json={
                "role": "user",
                "content": "Legacy question",
                "retry_message_id": asst_id,
            },
        )
        self.assertEqual(bad_role.status_code, 422)

        # Reject message ID belonging to another conversation or unknown UUID -> 404
        cross_convo = client.post(
            f"/conversations/{cid_2}/messages",
            json={
                "role": "user",
                "content": "Legacy question",
                "retry_message_id": legacy_id,
            },
        )
        self.assertEqual(cross_convo.status_code, 404)
        missing_uuid = client.post(
            f"/conversations/{cid_1}/messages",
            json={
                "role": "user",
                "content": "Legacy question",
                "retry_message_id": str(uuid.uuid4()),
            },
        )
        self.assertEqual(missing_uuid.status_code, 404)

        # Unanswered message WITH client_message_id retried via both retry_message_id & client_message_id
        with self.SessionFactory() as db:
            cid_user = Message(
                conversation_id=uuid.UUID(cid_2),
                role="user",
                content="With client id",
                client_message_id="cmsg-existing-1",
            )
            db.add(cid_user)
            db.commit()
            db.refresh(cid_user)
            cid_user_id = str(cid_user.id)

        retry_with_cid = client.post(
            f"/conversations/{cid_2}/messages",
            json={
                "role": "user",
                "content": "With client id",
                "client_message_id": "cmsg-existing-1",
                "retry_message_id": cid_user_id,
            },
        )
        self.assertEqual(retry_with_cid.status_code, 201)
        self.assertEqual(retry_with_cid.json()["user_message"]["id"], cid_user_id)
        self.assertEqual(len(llm.calls), 2)

        hist_1 = client.get(f"/conversations/{cid_1}/messages").json()
        self.assertEqual([m["role"] for m in hist_1["items"]], ["user", "assistant"])
        hist_2 = client.get(f"/conversations/{cid_2}/messages").json()
        self.assertEqual([m["role"] for m in hist_2["items"]], ["user", "assistant"])

    def test_cross_user_message_retry_and_replay_rejected_without_agent_execution(self) -> None:
        dispatcher = _FakeDispatcher({"What is LoRA?": [self.passages["lora_intro"]]})
        llm = _FakeLLM(answer="LoRA freezes pre-trained weights [1].")
        alice_client = self._make_client(dispatcher=dispatcher, llm=llm, auth_headers=self.headers_a)
        bob_client = self._make_client(dispatcher=dispatcher, llm=llm, auth_headers=self.headers_b)
        anon_client = self._make_client(dispatcher=dispatcher, llm=llm, auth_headers={})

        alice_cid = alice_client.post("/conversations", json={"title": "Alice Private Thread"}).json()["id"]
        # Seed an incomplete user message with client_message_id in Alice's conversation.
        with self.SessionFactory() as db:
            alice_msg = Message(
                conversation_id=uuid.UUID(alice_cid),
                role="user",
                content="Alice incomplete question",
                client_message_id="alice-idemp-1",
            )
            db.add(alice_msg)
            db.commit()
            db.refresh(alice_msg)
            alice_msg_id = str(alice_msg.id)

        # Unauthenticated POST -> 401 before agent/retrieval/LLM.
        self.assertEqual(
            anon_client.post(
                f"/conversations/{alice_cid}/messages",
                json={"role": "user", "content": "Unauth attempt"},
            ).status_code,
            401,
        )
        # Bob cannot submit new message, replay client_message_id, or retry retry_message_id in Alice's thread.
        for payload in (
            {"role": "user", "content": "Bob hijack"},
            {"role": "user", "content": "Alice incomplete question", "client_message_id": "alice-idemp-1"},
            {"role": "user", "content": "Alice incomplete question", "retry_message_id": alice_msg_id},
        ):
            self.assertEqual(
                bob_client.post(f"/conversations/{alice_cid}/messages", json=payload).status_code,
                404,
            )

        self.assertEqual(dispatcher.calls, [])
        self.assertEqual(llm.calls, [])
        self.assertEqual(alice_client.get(f"/conversations/{alice_cid}/messages").json()["total"], 1)

    def test_create_message_sanitizes_database_errors_and_preserves_agent_errors(self) -> None:
        dispatcher = _FakeDispatcher({"What is LoRA?": [self.passages["lora_intro"]]})
        llm = _FakeLLM(answer="LoRA freezes pre-trained weights [1].")
        client = self._make_client(dispatcher=dispatcher, llm=llm, auth_headers=self.headers_a)
        cid = client.post("/conversations", json={"title": "Sanitized 503"}).json()["id"]

        orig_execute = Session.execute

        def _failing_execute(self_sess, statement, *args, **kwargs):
            if "ORDER BY messages.created_at DESC" in str(statement):
                raise OperationalError(
                    "SELECT * FROM messages WHERE password_hash='leak'",
                    {},
                    Exception("raw-postgres-internal-detail"),
                )
            return orig_execute(self_sess, statement, *args, **kwargs)

        api_logger = logging.getLogger("app.api.conversations")
        prev_api_disabled = api_logger.disabled
        svc_logger = logging.getLogger("app.services.conversations")
        prev_svc_disabled = svc_logger.disabled
        api_logger.disabled = False
        svc_logger.disabled = False
        try:
            with self.assertLogs("app.api.conversations", level="ERROR") as api_logs:
                with patch.object(Session, "execute", autospec=True, side_effect=_failing_execute):
                    db_err_resp = client.post(
                        f"/conversations/{cid}/messages",
                        json={"role": "user", "content": "What is LoRA?"},
                    )
        finally:
            api_logger.disabled = prev_api_disabled
            svc_logger.disabled = prev_svc_disabled
        self.assertEqual(db_err_resp.status_code, 503)
        self.assertEqual(
            db_err_resp.json()["detail"],
            "Conversation database service is unavailable.",
        )
        self.assertNotIn("raw-postgres-internal-detail", db_err_resp.text)
        self.assertNotIn("password_hash", db_err_resp.text)
        self.assertTrue(any("Database failure" in line for line in api_logs.output))

        # Agent-specific 503 errors keep their clear non-DB messages
        temp_llm = _FakeLLM(error=LLMError("503 service unavailable"))
        temp_client = self._make_client(dispatcher=dispatcher, llm=temp_llm, auth_headers=self.headers_a)
        temp_resp = temp_client.post(
            f"/conversations/{cid}/messages",
            json={"role": "user", "content": "What is LoRA?"},
        )
        self.assertEqual(temp_resp.status_code, 503)
        self.assertIn("temporarily busy", temp_resp.json()["detail"])


if __name__ == "__main__":
    unittest.main()
