"""Unit and migration tests for RetrieveIQ's database models and Alembic setup."""

from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic import command as alembic_command
from sqlalchemy import event, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.db import (  # noqa: E402
    Base,
    Citation,
    Conversation,
    Document,
    DocumentChunk,
    EvaluationRun,
    Message,
    SessionLocal,
    User,
    check_database_connection,
    create_db_engine,
    engine,
    get_db,
)
from app.ingestion.chunker import chunk_pages  # noqa: E402

EXPECTED_TABLES = {
    "users",
    "documents",
    "document_chunks",
    "conversations",
    "messages",
    "citations",
    "evaluation_runs",
}


def _create_sqlite_session_factory() -> tuple[object, sessionmaker[Session]]:
    """Create an isolated in-memory SQLite engine with foreign keys enabled."""
    sqlite_engine = create_db_engine("sqlite:///:memory:")

    @event.listens_for(sqlite_engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=sqlite_engine)
    factory = sessionmaker(
        bind=sqlite_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
        class_=Session,
    )
    return sqlite_engine, factory


class TestDatabaseSchemaAndModels(unittest.TestCase):
    """Isolated structural and behavioral tests for ORM models and DB setup."""

    def test_all_seven_tables_and_expected_columns_exist(self) -> None:
        """Verify all seven required tables and core columns are registered."""
        self.assertEqual(set(Base.metadata.tables.keys()), EXPECTED_TABLES)

        expected_columns = {
            "users": {
                "id",
                "email",
                "password_hash",
                "is_active",
                "role",
                "token_version",
                "created_at",
            },
            "documents": {
                "id",
                "user_id",
                "is_shared",
                "doc_id",
                "title",
                "filename",
                "file_path",
                "page_count",
                "status",
                "error_message",
                "created_at",
            },
            "document_chunks": {
                "chunk_id",
                "document_id",
                "doc_id",
                "page",
                "text",
                "created_at",
            },
            "conversations": {"id", "user_id", "title", "created_at", "updated_at"},
            "messages": {
                "id",
                "conversation_id",
                "role",
                "content",
                "client_message_id",
                "created_at",
            },
            "citations": {
                "id",
                "message_id",
                "chunk_id",
                "doc_id",
                "page",
                "citation_number",
                "created_at",
            },
            "evaluation_runs": {"id", "run_name", "metrics", "status", "created_at"},
        }
        for table_name, cols in expected_columns.items():
            table = Base.metadata.tables[table_name]
            self.assertEqual(set(table.columns.keys()), cols)

        # Citations must reference document_chunks rather than duplicating chunk text.
        self.assertNotIn("text", Base.metadata.tables["citations"].columns)

    def test_foreign_keys_and_unique_indexes(self) -> None:
        """Verify foreign-key targets and unique constraints/indexes."""
        tables = Base.metadata.tables

        def fk_targets(table_name: str) -> set[tuple[str, str]]:
            return {
                (fk.column.table.name, fk.column.name)
                for fk in tables[table_name].foreign_keys
            }

        self.assertEqual(fk_targets("documents"), {("users", "id")})
        self.assertEqual(fk_targets("document_chunks"), {("documents", "id")})
        self.assertEqual(fk_targets("conversations"), {("users", "id")})
        self.assertEqual(fk_targets("messages"), {("conversations", "id")})
        self.assertEqual(
            fk_targets("citations"),
            {("messages", "id"), ("document_chunks", "chunk_id")},
        )

        user_email_idx = [ix for ix in tables["users"].indexes if list(ix.columns.keys()) == ["email"]]
        self.assertTrue(user_email_idx and user_email_idx[0].unique)

        doc_id_idx = [ix for ix in tables["documents"].indexes if list(ix.columns.keys()) == ["doc_id"]]
        self.assertTrue(doc_id_idx and doc_id_idx[0].unique)

        self.assertEqual(
            [col.name for col in tables["document_chunks"].primary_key.columns],
            ["chunk_id"],
        )

    def test_chunk_metadata_preservation_and_relationships(self) -> None:
        """Verify Phase 2 chunk_id, doc_id, page, and text persist identically."""
        sqlite_engine, factory = _create_sqlite_session_factory()
        try:
            phase2_chunks = chunk_pages(
                [
                    {
                        "doc_id": "attention_is_all_you_need",
                        "page": 4,
                        "text": "Scaled Dot-Product Attention divides dot products by sqrt(d_k).",
                    }
                ],
                chunk_size=500,
                chunk_overlap=75,
            )
            self.assertEqual(len(phase2_chunks), 1)
            expected_chunk = phase2_chunks[0]

            with factory() as session:
                user = User(email="researcher@retrieveiq.local", password_hash="hashed_pw")
                shared_doc = Document(
                    user_id=None,
                    doc_id="attention_is_all_you_need",
                    title="Attention Is All You Need",
                    filename="attention_is_all_you_need.pdf",
                    file_path="backend/data/papers/attention_is_all_you_need.pdf",
                    page_count=15,
                    status="indexed",
                )
                session.add_all([user, shared_doc])
                session.flush()

                db_chunk = DocumentChunk(
                    chunk_id=expected_chunk["chunk_id"],
                    document_id=shared_doc.id,
                    doc_id=expected_chunk["doc_id"],
                    page=expected_chunk["page"],
                    text=expected_chunk["text"],
                )
                convo = Conversation(user_id=user.id, title="Transformer Notes")
                session.add_all([db_chunk, convo])
                session.flush()

                msg = Message(
                    conversation_id=convo.id,
                    role="assistant",
                    content="It scales dot products by 1/sqrt(d_k).",
                )
                session.add(msg)
                session.flush()

                citation = Citation(
                    message_id=msg.id,
                    chunk_id=db_chunk.chunk_id,
                    doc_id=db_chunk.doc_id,
                    page=db_chunk.page,
                )
                eval_run = EvaluationRun(
                    run_name="baseline_v1",
                    metrics={"recall_at_5": 0.88, "citation_precision": 0.92},
                    status="completed",
                )
                session.add_all([citation, eval_run])
                session.commit()

                stored_chunk = session.get(DocumentChunk, expected_chunk["chunk_id"])
                self.assertIsNotNone(stored_chunk)
                assert stored_chunk is not None
                self.assertEqual(stored_chunk.chunk_id, expected_chunk["chunk_id"])
                self.assertEqual(stored_chunk.doc_id, "attention_is_all_you_need")
                self.assertEqual(stored_chunk.page, 4)
                self.assertEqual(stored_chunk.text, expected_chunk["text"])
                self.assertEqual(stored_chunk.document.doc_id, "attention_is_all_you_need")
                self.assertEqual(len(msg.citations), 1)
                self.assertEqual(msg.citations[0].chunk.chunk_id, expected_chunk["chunk_id"])
                self.assertEqual(eval_run.metrics["citation_precision"], 0.92)
        finally:
            sqlite_engine.dispose()

    def test_unique_constraints_and_cascades(self) -> None:
        """Verify unique violations raise IntegrityError and cascades clean children."""
        sqlite_engine, factory = _create_sqlite_session_factory()
        try:
            with factory() as session:
                u1 = User(email="dup@retrieveiq.local", password_hash="pw1")
                session.add(u1)
                session.commit()

                u2 = User(email="dup@retrieveiq.local", password_hash="pw2")
                session.add(u2)
                with self.assertRaises(IntegrityError):
                    session.commit()
                session.rollback()

                d1 = Document(
                    user_id=u1.id,
                    doc_id="bert",
                    title="BERT",
                    filename="bert.pdf",
                    file_path="backend/data/papers/bert.pdf",
                    page_count=16,
                    status="indexed",
                )
                session.add(d1)
                session.commit()

                d2 = Document(
                    user_id=u1.id,
                    doc_id="bert",
                    title="BERT Duplicate",
                    filename="bert.pdf",
                    file_path="backend/data/papers/bert.pdf",
                    page_count=16,
                )
                session.add(d2)
                with self.assertRaises(IntegrityError):
                    session.commit()
                session.rollback()

                chunk = DocumentChunk(
                    chunk_id="bert_p0001_c0000_test12345678",
                    document_id=d1.id,
                    doc_id="bert",
                    page=1,
                    text="BERT stands for Bidirectional Encoder Representations from Transformers.",
                )
                convo = Conversation(user_id=u1.id, title="BERT Q&A")
                session.add_all([chunk, convo])
                session.flush()
                msg = Message(conversation_id=convo.id, role="assistant", content="BERT answer.")
                session.add(msg)
                session.flush()
                cit = Citation(
                    message_id=msg.id,
                    chunk_id=chunk.chunk_id,
                    doc_id="bert",
                    page=1,
                )
                session.add(cit)
                session.commit()

                doc_uuid = d1.id
                chunk_id = chunk.chunk_id
                convo_id = convo.id
                msg_id = msg.id
                cit_id = cit.id

                # Deleting user keeps document (SET NULL) while cascading conversations -> messages -> citations.
                session.delete(u1)
                session.commit()
                session.expire_all()

                remaining_doc = session.get(Document, doc_uuid)
                self.assertIsNotNone(remaining_doc)
                assert remaining_doc is not None
                self.assertIsNone(remaining_doc.user_id)
                self.assertIsNone(session.get(Conversation, convo_id))
                self.assertIsNone(session.get(Message, msg_id))
                self.assertIsNone(session.get(Citation, cit_id))
                self.assertIsNotNone(session.get(DocumentChunk, chunk_id))
        finally:
            sqlite_engine.dispose()

    def test_get_db_dependency_lifecycle_and_rollback(self) -> None:
        """Verify FastAPI get_db yields a session, rolls back on error, and closes."""
        sqlite_engine, factory = _create_sqlite_session_factory()
        try:
            with patch("app.db.session.SessionLocal", factory):
                gen = get_db()
                session = next(gen)
                self.assertIsInstance(session, Session)
                with patch.object(session, "rollback", wraps=session.rollback) as mock_rb:
                    with patch.object(session, "close", wraps=session.close) as mock_close:
                        with self.assertRaises(RuntimeError):
                            gen.throw(RuntimeError("simulated request failure"))
                        mock_rb.assert_called_once()
                        mock_close.assert_called_once()
        finally:
            sqlite_engine.dispose()

    def test_engine_and_session_factory_use_project_settings(self) -> None:
        """Verify module-level engine and SessionLocal reflect settings."""
        settings = get_settings()
        self.assertEqual(engine.url.database, settings.postgres_db)
        self.assertEqual(engine.url.username, settings.postgres_user)
        self.assertIs(SessionLocal.kw["bind"], engine)


class TestAlembicConfiguration(unittest.TestCase):
    """Verify Alembic configuration, revision history, and PostgreSQL DDL output."""

    def test_alembic_ini_and_initial_revision_offline_sql(self) -> None:
        """Verify Alembic revision graph, PostgreSQL offline SQL, and SQLite upgrade/downgrade."""
        alembic_ini = BACKEND_DIR / "alembic.ini"
        self.assertTrue(alembic_ini.exists())

        cfg = Config(str(alembic_ini))
        self.assertFalse(cfg.get_main_option("sqlalchemy.url"))

        script_dir = ScriptDirectory.from_config(cfg)
        heads = script_dir.get_heads()
        self.assertEqual(heads, ["0391d5f854d9"])
        head_rev = script_dir.get_revision("0391d5f854d9")
        self.assertEqual(head_rev.down_revision, "c03b8e2d403b")

        sql_buffer = io.StringIO()
        with redirect_stdout(sql_buffer):
            alembic_command.upgrade(cfg, "head", sql=True)
        rendered_upgrade = sql_buffer.getvalue()

        for table_name in EXPECTED_TABLES:
            self.assertIn(f"CREATE TABLE {table_name}", rendered_upgrade)
        self.assertIn("JSONB", rendered_upgrade)
        self.assertIn("ALTER TABLE documents ADD COLUMN error_message TEXT", rendered_upgrade)
        self.assertIn("ALTER TABLE citations ADD COLUMN citation_number INTEGER", rendered_upgrade)
        self.assertIn("uq_citations_message_id_citation_number", rendered_upgrade)
        self.assertIn("ALTER TABLE messages ADD COLUMN client_message_id VARCHAR(128)", rendered_upgrade)
        self.assertIn("uq_messages_conversation_id_client_message_id", rendered_upgrade)
        self.assertIn("ALTER TABLE users ADD COLUMN is_active BOOLEAN", rendered_upgrade)
        self.assertIn("ALTER TABLE users ADD COLUMN role VARCHAR(32)", rendered_upgrade)
        self.assertIn("ALTER TABLE users ADD COLUMN token_version INTEGER", rendered_upgrade)
        self.assertIn("ALTER TABLE documents ADD COLUMN is_shared BOOLEAN", rendered_upgrade)

        down_buffer = io.StringIO()
        with redirect_stdout(down_buffer):
            alembic_command.downgrade(cfg, "0391d5f854d9:c03b8e2d403b", sql=True)
        rendered_downgrade = down_buffer.getvalue()
        self.assertIn("ALTER TABLE documents DROP COLUMN is_shared", rendered_downgrade)

    def test_alembic_upgrade_and_downgrade_on_isolated_sqlite_db(self) -> None:
        """Verify Alembic upgrade and downgrade cleanly apply and revert Stage 2.1, Stage 5, and idempotency columns."""
        import tempfile

        alembic_ini = BACKEND_DIR / "alembic.ini"
        with tempfile.TemporaryDirectory() as tmp_dir:
            sqlite_path = Path(tmp_dir) / "alembic_test.db"
            cfg = Config(str(alembic_ini))
            cfg.set_main_option("sqlalchemy.url", f"sqlite:///{sqlite_path}")

            alembic_command.upgrade(cfg, "dd06047d6bae")
            eng = create_db_engine(f"sqlite:///{sqlite_path}")
            try:
                cols_before = {col["name"] for col in inspect(eng).get_columns("documents")}
                self.assertNotIn("error_message", cols_before)

                alembic_command.upgrade(cfg, "e9a7a54c450e")
                cols_after = {col["name"] for col in inspect(eng).get_columns("documents")}
                self.assertIn("error_message", cols_after)
                cit_cols_before = {col["name"] for col in inspect(eng).get_columns("citations")}
                self.assertNotIn("citation_number", cit_cols_before)

                alembic_command.upgrade(cfg, "947a2d2f94f7")
                cit_cols_after = {col["name"] for col in inspect(eng).get_columns("citations")}
                self.assertIn("citation_number", cit_cols_after)
                msg_cols_before = {col["name"] for col in inspect(eng).get_columns("messages")}
                self.assertNotIn("client_message_id", msg_cols_before)

                alembic_command.upgrade(cfg, "8a441b7a7554")
                msg_cols_after = {col["name"] for col in inspect(eng).get_columns("messages")}
                self.assertIn("client_message_id", msg_cols_after)
                user_cols_before = {col["name"] for col in inspect(eng).get_columns("users")}
                self.assertNotIn("is_active", user_cols_before)

                alembic_command.upgrade(cfg, "c03b8e2d403b")
                user_cols_after = {col["name"] for col in inspect(eng).get_columns("users")}
                self.assertTrue({"is_active", "role", "token_version"}.issubset(user_cols_after))
                doc_cols_before_shared = {col["name"] for col in inspect(eng).get_columns("documents")}
                self.assertNotIn("is_shared", doc_cols_before_shared)

                alembic_command.upgrade(cfg, "head")
                doc_cols_after_shared = {col["name"] for col in inspect(eng).get_columns("documents")}
                self.assertIn("is_shared", doc_cols_after_shared)

                alembic_command.downgrade(cfg, "c03b8e2d403b")
                doc_cols_reverted_shared = {col["name"] for col in inspect(eng).get_columns("documents")}
                self.assertNotIn("is_shared", doc_cols_reverted_shared)

                alembic_command.downgrade(cfg, "8a441b7a7554")
                user_cols_reverted = {col["name"] for col in inspect(eng).get_columns("users")}
                self.assertNotIn("is_active", user_cols_reverted)
                self.assertNotIn("role", user_cols_reverted)
                self.assertNotIn("token_version", user_cols_reverted)

                alembic_command.downgrade(cfg, "947a2d2f94f7")
                msg_cols_reverted = {col["name"] for col in inspect(eng).get_columns("messages")}
                self.assertNotIn("client_message_id", msg_cols_reverted)

                alembic_command.downgrade(cfg, "e9a7a54c450e")
                cit_cols_reverted = {col["name"] for col in inspect(eng).get_columns("citations")}
                self.assertNotIn("citation_number", cit_cols_reverted)

                alembic_command.downgrade(cfg, "dd06047d6bae")
                cols_reverted = {col["name"] for col in inspect(eng).get_columns("documents")}
                self.assertNotIn("error_message", cols_reverted)
            finally:
                eng.dispose()

    def test_postgres_integration_if_available(self) -> None:
        """Verify live PostgreSQL connectivity and schema when database is reachable."""
        if not check_database_connection():
            self.skipTest(
                "Configured PostgreSQL instance is not reachable/authenticated from test runner."
            )

        inspector = inspect(engine)
        existing_tables = set(inspector.get_table_names())
        if not EXPECTED_TABLES.issubset(existing_tables):
            self.skipTest(
                f"PostgreSQL reachable, but migrations have not been applied yet (tables={sorted(existing_tables)})."
            )
        self.assertTrue(EXPECTED_TABLES.issubset(existing_tables))


if __name__ == "__main__":
    unittest.main()
