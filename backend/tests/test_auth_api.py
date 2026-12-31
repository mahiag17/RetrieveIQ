"""Offline Stage 10.2 tests for password security, JWT lifecycle, /auth/* API, and get_current_user."""

from __future__ import annotations

import logging
import secrets
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt as pyjwt
from fastapi.testclient import TestClient
from sqlalchemy import event, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.auth import (  # noqa: E402
    PasswordValidationError,
    TokenValidationError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.config import Settings, get_settings  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models import Citation, Conversation, Document, DocumentChunk, Message, User  # noqa: E402
from app.db.session import create_db_engine, get_db  # noqa: E402
from app.main import create_app  # noqa: E402
from app.services.conversations import GUEST_USER_EMAIL, get_or_create_guest_user  # noqa: E402


class TestPasswordSecurity(unittest.TestCase):
    """Verify Argon2 password hashing, verification, policy checks, and guest safety."""

    def test_argon2_hash_verify_and_legacy_guest_placeholder(self) -> None:
        hashed = hash_password("StrongPass123!")
        self.assertTrue(hashed.startswith("$argon2"))
        self.assertNotIn("StrongPass123!", hashed)

        self.assertTrue(verify_password("StrongPass123!", hashed))
        self.assertFalse(verify_password("WrongPass123!", hashed))
        self.assertFalse(verify_password("", hashed))
        self.assertFalse(verify_password("anything", "!disabled-guest-account!"))
        self.assertFalse(verify_password("anything", None))

        for bad_pw in ("", "       ", "short7", "x" * 129):
            with self.assertRaises(PasswordValidationError):
                hash_password(bad_pw)

    def test_verify_password_safely_rejects_malformed_and_truncated_argon2_hashes(self) -> None:
        hashed = hash_password("StrongPass123!")
        parts = hashed.split("$")
        invalid_hashes = [
            # Completely malformed / severely truncated (UnknownHashError)
            "$argon2id$malformed-hash",
            hashed[:25],
            "$argon2x$v=19$m=65536,t=3,p=4$c29tZXNhbHQ$c29tZWhhc2g",
            "$argon2id$v=19$m=bad,t=3,p=4$c29tZXNhbHQ$c29tZWhhc2g",
            # Structurally matched by regex but failing Argon2 decoding/params (HashVerificationError)
            hashed[:-10],
            "$".join(parts[:-1]),
            "$".join(parts[:-2]),
            f"{hashed[:-2]}!!",
            hashed.replace("m=65536", "m=0"),
            hashed.replace("t=3", "t=0"),
            hashed.replace("p=4", "p=0"),
            # Non-ASCII hash string that matches regex but cannot be ASCII-encoded for argon2-cffi
            "$".join(parts[:-1] + ["dïgest"]),
        ]
        for bad_hash in invalid_hashes:
            with self.subTest(bad_hash=bad_hash):
                self.assertFalse(verify_password("StrongPass123!", bad_hash))

        # Preserve valid and wrong-password behavior alongside malformed-hash checks.
        self.assertTrue(verify_password("StrongPass123!", hashed))
        self.assertFalse(verify_password("WrongPass123!", hashed))
        self.assertFalse(verify_password("StrongPass123!", "!disabled-guest-account!"))


class TestJWTService(unittest.TestCase):
    """Verify JWT signing, strict claim verification, and rejection of invalid tokens."""

    def setUp(self) -> None:
        self.secret = secrets.token_urlsafe(48)
        self.settings = Settings(
            _env_file=None,
            app_env="test",
            jwt_secret_key=self.secret,
            jwt_algorithm="HS256",
            access_token_expire_minutes=30,
        )
        self.user_id = uuid.uuid4()

    def test_jwt_encode_decode_round_trip(self) -> None:
        token, expires_in = create_access_token(
            user_id=self.user_id,
            token_version=2,
            settings=self.settings,
        )
        self.assertEqual(expires_in, 1800)

        payload = decode_access_token(token, settings=self.settings)
        self.assertEqual(payload.user_id, self.user_id)
        self.assertEqual(payload.token_version, 2)
        self.assertLessEqual(payload.issued_at, payload.expires_at)

    def test_rejects_expired_token(self) -> None:
        token, _ = create_access_token(
            user_id=self.user_id,
            token_version=0,
            settings=self.settings,
            expires_delta=timedelta(seconds=1),
        )
        # Re-encode with past exp using the same secret to test expiry deterministically.
        past = datetime.now(timezone.utc) - timedelta(minutes=5)
        expired = pyjwt.encode(
            {
                "sub": str(self.user_id),
                "ver": 0,
                "iat": int((past - timedelta(minutes=5)).timestamp()),
                "exp": int(past.timestamp()),
            },
            self.secret,
            algorithm="HS256",
        )
        self.assertTrue(token)
        with self.assertRaises(TokenValidationError):
            decode_access_token(expired, settings=self.settings)

    def test_rejects_invalid_signature(self) -> None:
        other_secret = secrets.token_urlsafe(48)
        forged = pyjwt.encode(
            {
                "sub": str(self.user_id),
                "ver": 0,
                "iat": int(datetime.now(timezone.utc).timestamp()),
                "exp": int((datetime.now(timezone.utc) + timedelta(minutes=15)).timestamp()),
            },
            other_secret,
            algorithm="HS256",
        )
        with self.assertRaises(TokenValidationError):
            decode_access_token(forged, settings=self.settings)

    def test_rejects_malformed_subject_and_invalid_version(self) -> None:
        now = datetime.now(timezone.utc)
        for bad_claims in (
            {"sub": "not-a-uuid", "ver": 0},
            {"sub": str(self.user_id), "ver": "0"},
            {"sub": str(self.user_id), "ver": True},
            {"sub": str(self.user_id), "ver": -1},
        ):
            tok = pyjwt.encode(
                {
                    **bad_claims,
                    "iat": int(now.timestamp()),
                    "exp": int((now + timedelta(minutes=15)).timestamp()),
                },
                self.secret,
                algorithm="HS256",
            )
            with self.assertRaises(TokenValidationError):
                decode_access_token(tok, settings=self.settings)

    def test_rejects_unsupported_or_mismatched_algorithm(self) -> None:
        now = datetime.now(timezone.utc)
        claims = {
            "sub": str(self.user_id),
            "ver": 0,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=15)).timestamp()),
        }
        alg_none = pyjwt.encode(claims, key=None, algorithm="none")
        with self.assertRaises(TokenValidationError):
            decode_access_token(alg_none, settings=self.settings)

        alg_hs512 = pyjwt.encode(claims, self.secret, algorithm="HS512")
        with self.assertRaises(TokenValidationError):
            decode_access_token(alg_hs512, settings=self.settings)


class TestAuthAPIAndDependency(unittest.TestCase):
    """Offline API tests for /auth/register, /auth/login, /auth/me, and get_current_user."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "auth_api.db"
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
        self.jwt_secret = secrets.token_urlsafe(48)
        self.settings = Settings(
            _env_file=None,
            app_env="test",
            jwt_secret_key=self.jwt_secret,
            jwt_algorithm="HS256",
            access_token_expire_minutes=30,
        )

    def tearDown(self) -> None:
        self.engine.dispose()
        self.tmp_dir.cleanup()

    def _make_client(self, *, settings_override: Settings | None = None) -> TestClient:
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

        active_settings = settings_override if settings_override is not None else self.settings
        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_settings] = lambda: active_settings
        return TestClient(app)

    def test_register_success_duplicate_rejection_and_safe_fields(self) -> None:
        client = self._make_client()

        resp = client.post(
            "/auth/register",
            json={
                "email": "  Alice.Researcher@Example.COM ",
                "password": "StrongPassword!123",
                # Privilege-escalation attempts must never apply.
                "role": "admin",
                "is_active": False,
                "token_version": 99,
            },
        )
        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self.assertEqual(data["token_type"], "bearer")
        self.assertEqual(data["expires_in"], 1800)
        self.assertTrue(data["access_token"])

        user_payload = data["user"]
        self.assertEqual(user_payload["email"], "alice.researcher@example.com")
        self.assertTrue(user_payload["is_active"])
        self.assertEqual(user_payload["role"], "user")
        self.assertNotIn("password_hash", user_payload)
        self.assertNotIn("password", user_payload)
        self.assertNotIn("password_hash", resp.text)

        # DB row must store Argon2 hash, not plaintext, with token_version=0.
        with self.SessionFactory() as db:
            row = db.execute(
                select(User).where(User.email == "alice.researcher@example.com")
            ).scalar_one()
            self.assertTrue(row.password_hash.startswith("$argon2"))
            self.assertNotEqual(row.password_hash, "StrongPassword!123")
            self.assertEqual(row.role, "user")
            self.assertTrue(row.is_active)
            self.assertEqual(row.token_version, 0)

        # Duplicate email (case-insensitive) returns 409 Conflict.
        dup = client.post(
            "/auth/register",
            json={
                "email": "ALICE.RESEARCHER@example.com",
                "password": "AnotherPassword!123",
            },
        )
        self.assertEqual(dup.status_code, 409)

        # Invalid email or short password returns 422.
        self.assertEqual(
            client.post("/auth/register", json={"email": "not-an-email", "password": "StrongPassword!123"}).status_code,
            422,
        )
        self.assertEqual(
            client.post("/auth/register", json={"email": "bob@example.com", "password": "short"}).status_code,
            422,
        )

    def test_login_success_and_generic_401_for_invalid_inactive_and_guest(self) -> None:
        client = self._make_client()

        reg = client.post(
            "/auth/register",
            json={"email": "bob@example.com", "password": "BobPassword!123"},
        )
        self.assertEqual(reg.status_code, 201)

        # Login with trimmed uppercase email succeeds.
        login_ok = client.post(
            "/auth/login",
            json={"email": "  BOB@Example.COM ", "password": "BobPassword!123"},
        )
        self.assertEqual(login_ok.status_code, 200)
        login_data = login_ok.json()
        self.assertEqual(login_data["token_type"], "bearer")
        self.assertEqual(login_data["user"]["email"], "bob@example.com")
        self.assertNotIn("password_hash", login_data["user"])
        self.assertNotIn("password_hash", login_ok.text)

        # Wrong password, unknown email, inactive user, and legacy guest account
        # must all return identical generic 401 errors.
        bad_pw = client.post(
            "/auth/login",
            json={"email": "bob@example.com", "password": "WrongPassword!123"},
        )
        unknown = client.post(
            "/auth/login",
            json={"email": "nobody@example.com", "password": "WrongPassword!123"},
        )
        with self.SessionFactory() as db:
            guest = get_or_create_guest_user(db)
            self.assertEqual(guest.email, GUEST_USER_EMAIL)
            self.assertFalse(guest.is_active)
            self.assertEqual(guest.role, "guest")
        guest_login = client.post(
            "/auth/login",
            json={"email": GUEST_USER_EMAIL, "password": "!disabled-guest-account!"},
        )

        with self.SessionFactory() as db:
            bob = db.execute(select(User).where(User.email == "bob@example.com")).scalar_one()
            bob.is_active = False
            db.commit()
        inactive_login = client.post(
            "/auth/login",
            json={"email": "bob@example.com", "password": "BobPassword!123"},
        )

        for resp in (bad_pw, unknown, guest_login, inactive_login):
            self.assertEqual(resp.status_code, 401)
            self.assertEqual(resp.json()["detail"], "Invalid email or password.")
            self.assertEqual(resp.headers.get("www-authenticate"), "Bearer")

    def test_me_endpoint_requires_valid_active_matching_version_bearer_token(self) -> None:
        client = self._make_client()

        # Seed guest user to prove get_current_user never falls back to guest.
        with self.SessionFactory() as db:
            get_or_create_guest_user(db)

        # Missing or non-bearer authorization fails with 401.
        self.assertEqual(client.get("/auth/me").status_code, 401)
        self.assertEqual(
            client.get("/auth/me", headers={"Authorization": "Basic abc"}).status_code,
            401,
        )
        self.assertEqual(
            client.get("/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"}).status_code,
            401,
        )

        reg = client.post(
            "/auth/register",
            json={"email": "carol@example.com", "password": "CarolPassword!123"},
        )
        self.assertEqual(reg.status_code, 201)
        token = reg.json()["access_token"]
        user_id = reg.json()["user"]["id"]

        me_ok = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(me_ok.status_code, 200)
        me_json = me_ok.json()
        self.assertEqual(me_json["id"], user_id)
        self.assertEqual(me_json["email"], "carol@example.com")
        self.assertTrue(me_json["is_active"])
        self.assertEqual(me_json["role"], "user")
        self.assertNotIn("password_hash", me_json)
        self.assertNotIn("password_hash", me_ok.text)

        # Bumping token_version invalidates existing bearer tokens immediately.
        with self.SessionFactory() as db:
            carol = db.execute(select(User).where(User.email == "carol@example.com")).scalar_one()
            carol.token_version += 1
            db.commit()
        self.assertEqual(
            client.get("/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code,
            401,
        )

        # Issuing a new token works until user becomes inactive.
        re_login = client.post(
            "/auth/login",
            json={"email": "carol@example.com", "password": "CarolPassword!123"},
        )
        self.assertEqual(re_login.status_code, 200)
        new_token = re_login.json()["access_token"]
        self.assertEqual(
            client.get("/auth/me", headers={"Authorization": f"Bearer {new_token}"}).status_code,
            200,
        )

        with self.SessionFactory() as db:
            carol = db.execute(select(User).where(User.email == "carol@example.com")).scalar_one()
            carol.is_active = False
            db.commit()
        self.assertEqual(
            client.get("/auth/me", headers={"Authorization": f"Bearer {new_token}"}).status_code,
            401,
        )

    def test_missing_jwt_secret_returns_503_without_hardcoded_fallback(self) -> None:
        unconfigured = Settings(_env_file=None, app_env="development", jwt_secret_key=None)
        client = self._make_client(settings_override=unconfigured)

        reg = client.post(
            "/auth/register",
            json={"email": "dan@example.com", "password": "DanPassword!123"},
        )
        self.assertEqual(reg.status_code, 503)

        # Failed registration due to unconfigured signing secret must not create orphan user.
        with self.SessionFactory() as db:
            self.assertIsNone(
                db.execute(select(User).where(User.email == "dan@example.com")).scalar_one_or_none()
            )

    def test_guest_jwt_rejected_and_get_guest_user_not_used_on_routes(self) -> None:
        from app.api import dependencies as deps_mod

        self.assertFalse(hasattr(deps_mod, "get_guest_user"))
        app = create_app()
        for route in app.routes:
            dependant = getattr(route, "dependant", None)
            if dependant is not None:
                dep_calls = [str(d.call) for d in getattr(dependant, "dependencies", [])]
                self.assertFalse(any("get_guest_user" in c for c in dep_calls))

        client = self._make_client()
        with self.SessionFactory() as db:
            guest = get_or_create_guest_user(db)
            self.assertFalse(guest.is_active)
            self.assertEqual(guest.role, "guest")
            guest_token, _ = create_access_token(
                user_id=guest.id,
                token_version=guest.token_version,
                settings=self.settings,
            )

        guest_headers = {"Authorization": f"Bearer {guest_token}"}
        for method, path in (
            ("GET", "/auth/me"),
            ("GET", "/documents"),
            ("GET", "/conversations"),
            ("POST", "/conversations"),
            ("GET", "/evaluations"),
        ):
            self.assertEqual(
                client.request(method, path, headers=guest_headers).status_code,
                401,
            )
        self.assertEqual(
            client.post("/chat", headers=guest_headers, json={"question": "What is BERT?"}).status_code,
            401,
        )

        # Even if a legacy database row still has is_active=True / role='user' for guest email,
        # get_current_user() still rejects tokens for the disabled guest account.
        with self.SessionFactory() as db:
            guest_row = db.execute(select(User).where(User.email == GUEST_USER_EMAIL)).scalar_one()
            guest_row.is_active = True
            guest_row.role = "user"
            db.commit()
            legacy_token, _ = create_access_token(
                user_id=guest_row.id,
                token_version=guest_row.token_version,
                settings=self.settings,
            )
        self.assertEqual(
            client.get("/auth/me", headers={"Authorization": f"Bearer {legacy_token}"}).status_code,
            401,
        )

    def test_app_lifespan_hardens_legacy_guest_in_place_without_creating_row_or_rewriting(self) -> None:
        from unittest.mock import patch

        request_db_calls = 0

        def _build_lifespan_app():
            app = create_app()

            def _override_db():
                nonlocal request_db_calls
                request_db_calls += 1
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
            return app

        created_startup_sessions: list[Session] = []
        close_counts = {"n": 0}

        def _tracked_startup_session() -> Session:
            sess = self.SessionFactory()
            created_startup_sessions.append(sess)
            orig_close = sess.close

            def _tracked_close() -> None:
                close_counts["n"] += 1
                orig_close()

            sess.close = _tracked_close  # type: ignore[method-assign]
            return sess

        # 1. Clean database with no guest row: startup must NOT create a new guest user
        #    and must NOT touch request-level get_db dependency overrides.
        with patch("app.main.get_startup_db_session", side_effect=_tracked_startup_session):
            with TestClient(_build_lifespan_app()) as client:
                self.assertEqual(request_db_calls, 0)
                self.assertEqual(close_counts["n"], 1)
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(request_db_calls, 0)
        with self.SessionFactory() as db:
            self.assertIsNone(
                db.execute(select(User).where(User.email == GUEST_USER_EMAIL)).scalar_one_or_none()
            )

        # 2. Seed an unhardened legacy guest row with existing conversation, messages, and citation.
        with self.SessionFactory() as db:
            legacy_guest = User(
                email=GUEST_USER_EMAIL,
                password_hash=hash_password("LegacyGuestPass123!"),
                is_active=True,
                role="user",
                token_version=0,
            )
            db.add(legacy_guest)
            db.flush()

            doc = Document(
                user_id=None,
                is_shared=True,
                doc_id="legacy_ref",
                title="Legacy Reference",
                filename="legacy.pdf",
                file_path="backend/data/papers/legacy.pdf",
                page_count=1,
                status="completed",
            )
            db.add(doc)
            db.flush()
            chunk = DocumentChunk(
                chunk_id="legacy_ref_p0001_c0000_abcd1234ef56",
                document_id=doc.id,
                doc_id=doc.doc_id,
                page=1,
                text="Legacy guest preserved passage.",
            )
            db.add(chunk)
            convo = Conversation(user_id=legacy_guest.id, title="Pre-Auth Guest Thread")
            db.add(convo)
            db.flush()
            u_msg = Message(conversation_id=convo.id, role="user", content="Legacy Q")
            a_msg = Message(conversation_id=convo.id, role="assistant", content="Legacy A [1].")
            db.add_all([u_msg, a_msg])
            db.flush()
            cit = Citation(
                message_id=a_msg.id,
                chunk_id=chunk.chunk_id,
                doc_id=doc.doc_id,
                page=1,
                citation_number=1,
            )
            db.add(cit)
            db.commit()

            legacy_guest_id = legacy_guest.id
            convo_id = convo.id
            u_msg_id = u_msg.id
            a_msg_id = a_msg.id
            cit_id = cit.id

        # First real FastAPI lifespan startup hardens the legacy row in place via startup provider.
        with patch("app.main.get_startup_db_session", side_effect=_tracked_startup_session):
            with TestClient(_build_lifespan_app()) as client:
                self.assertEqual(close_counts["n"], 2)
                self.assertEqual(request_db_calls, 0)
                self.assertEqual(client.get("/health").status_code, 200)
                login_resp = client.post(
                    "/auth/login",
                    json={"email": GUEST_USER_EMAIL, "password": "LegacyGuestPass123!"},
                )
                self.assertEqual(login_resp.status_code, 401)
                self.assertEqual(request_db_calls, 1)
                stale_jwt, _ = create_access_token(
                    user_id=legacy_guest_id,
                    token_version=0,
                    settings=self.settings,
                )
                hardened_jwt, _ = create_access_token(
                    user_id=legacy_guest_id,
                    token_version=1,
                    settings=self.settings,
                )
                self.assertEqual(
                    client.get("/auth/me", headers={"Authorization": f"Bearer {stale_jwt}"}).status_code,
                    401,
                )
                self.assertEqual(
                    client.get("/auth/me", headers={"Authorization": f"Bearer {hardened_jwt}"}).status_code,
                    401,
                )

        with self.SessionFactory() as db:
            guest_after = db.get(User, legacy_guest_id)
            self.assertIsNotNone(guest_after)
            assert guest_after is not None
            self.assertFalse(guest_after.is_active)
            self.assertEqual(guest_after.role, "guest")
            self.assertEqual(guest_after.password_hash, "!disabled-guest-account!")
            self.assertEqual(guest_after.token_version, 1)

            # All legacy records remain intact under the original guest UUID.
            kept_convo = db.get(Conversation, convo_id)
            kept_u = db.get(Message, u_msg_id)
            kept_a = db.get(Message, a_msg_id)
            kept_cit = db.get(Citation, cit_id)
            self.assertIsNotNone(kept_convo)
            self.assertIsNotNone(kept_u)
            self.assertIsNotNone(kept_a)
            self.assertIsNotNone(kept_cit)
            assert kept_convo is not None and kept_cit is not None
            self.assertEqual(kept_convo.user_id, legacy_guest_id)
            self.assertEqual(kept_cit.message_id, a_msg_id)

        # 3. Second lifespan startup executes zero DB writes and keeps token_version unchanged.
        executed_sql: list[str] = []

        def _capture_sql(_conn, _cursor, statement, *_args):
            executed_sql.append(statement.strip().upper())

        event.listen(self.engine, "before_cursor_execute", _capture_sql)
        try:
            with patch("app.main.get_startup_db_session", side_effect=_tracked_startup_session):
                with TestClient(_build_lifespan_app()) as client:
                    self.assertEqual(close_counts["n"], 3)
                    self.assertEqual(client.get("/health").status_code, 200)
        finally:
            event.remove(self.engine, "before_cursor_execute", _capture_sql)

        self.assertTrue(any(stmt.startswith("SELECT") for stmt in executed_sql))
        self.assertFalse(
            any(stmt.startswith(("INSERT", "UPDATE", "DELETE")) for stmt in executed_sql),
            f"Unexpected write queries on already-hardened startup: {executed_sql}",
        )
        with self.SessionFactory() as db:
            guest_second = db.get(User, legacy_guest_id)
            assert guest_second is not None
            self.assertEqual(guest_second.token_version, 1)

        # 4. Graceful degradation if database fails during hardening, while still closing session.
        main_logger = logging.getLogger("app.main")
        prev_disabled = main_logger.disabled
        main_logger.disabled = False
        try:
            with patch("app.main.get_startup_db_session", side_effect=_tracked_startup_session):
                with patch(
                    "app.main.harden_legacy_guest_user",
                    side_effect=OperationalError("SELECT 1", {}, Exception("db down")),
                ):
                    with self.assertLogs("app.main", level="WARNING") as warn_logs:
                        with TestClient(create_app()) as degraded_client:
                            self.assertEqual(degraded_client.get("/health").status_code, 200)
            self.assertEqual(close_counts["n"], 4)
            self.assertTrue(any("Startup legacy guest hardening failed" in msg for msg in warn_logs.output))

            # 5. Session is still closed even if hardening raises an unexpected non-DB exception.
            with patch("app.main.get_startup_db_session", side_effect=_tracked_startup_session):
                with patch(
                    "app.main.harden_legacy_guest_user",
                    side_effect=RuntimeError("unexpected startup error"),
                ):
                    with self.assertRaises(RuntimeError):
                        with TestClient(create_app()):
                            pass
            self.assertEqual(close_counts["n"], 5)
        finally:
            main_logger.disabled = prev_disabled


if __name__ == "__main__":
    unittest.main()
