"""Offline Stage 10.1 tests for User auth fields, JWT settings, dependencies, and migration."""

from __future__ import annotations

import secrets
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from alembic import command as alembic_command
from alembic.config import Config
from alembic.script import ScriptDirectory
from pydantic import ValidationError
from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError
from pwdlib.hashers.argon2 import Argon2Hasher
from sqlalchemy import event, inspect, text
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import MIN_JWT_SECRET_LENGTH, Settings  # noqa: E402
from app.db import Base, User, create_db_engine  # noqa: E402
from app.services.conversations import get_or_create_guest_user  # noqa: E402


def _create_sqlite_session_factory() -> tuple[object, sessionmaker[Session]]:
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


class TestUserAuthFoundationModel(unittest.TestCase):
    """Verify User model defaults, nullability, and guest compatibility."""

    def test_user_column_definitions_and_defaults(self) -> None:
        table = User.__table__
        for col_name in ("is_active", "role", "token_version"):
            self.assertIn(col_name, table.columns)
            self.assertFalse(table.columns[col_name].nullable)

        sqlite_engine, factory = _create_sqlite_session_factory()
        try:
            with factory() as session:
                user = User(email="alice@retrieveiq.local", password_hash="hashed_pw")
                session.add(user)
                session.commit()
                session.refresh(user)

                self.assertTrue(user.is_active)
                self.assertIs(user.is_active, True)
                self.assertEqual(user.role, "user")
                self.assertEqual(user.token_version, 0)
                self.assertEqual(user.documents, [])
                self.assertEqual(user.conversations, [])

                # Newly created guest user is hardened (inactive, role='guest', disabled hash).
                guest = get_or_create_guest_user(session)
                self.assertFalse(guest.is_active)
                self.assertEqual(guest.role, "guest")
                self.assertEqual(guest.password_hash, "!disabled-guest-account!")
                self.assertEqual(guest.token_version, 0)

                # Pre-existing legacy active guest row is hardened in place without changing its UUID.
                legacy_id = guest.id
                guest.is_active = True
                guest.role = "user"
                session.commit()

                hardened = get_or_create_guest_user(session)
                self.assertEqual(hardened.id, legacy_id)
                self.assertFalse(hardened.is_active)
                self.assertEqual(hardened.role, "guest")
                self.assertEqual(hardened.password_hash, "!disabled-guest-account!")
                self.assertEqual(hardened.token_version, 1)
        finally:
            sqlite_engine.dispose()


class TestAuthSettingsValidation(unittest.TestCase):
    """Verify JWT settings defaults, validation rules, and secret non-exposure."""

    def test_defaults_in_development_and_explicit_strong_secret(self) -> None:
        dev_settings = Settings(_env_file=None, app_env="development")
        self.assertIsNone(dev_settings.jwt_secret_key)
        self.assertEqual(dev_settings.jwt_algorithm, "HS256")
        self.assertEqual(dev_settings.access_token_expire_minutes, 30)
        with self.assertRaises(ValueError):
            dev_settings.require_jwt_secret_key()

        strong_secret = secrets.token_urlsafe(48)
        configured = Settings(
            _env_file=None,
            app_env="production",
            jwt_secret_key=strong_secret,
            jwt_algorithm="hs512",
            access_token_expire_minutes=45,
        )
        self.assertEqual(configured.require_jwt_secret_key(), strong_secret)
        self.assertEqual(configured.jwt_algorithm, "HS512")
        self.assertEqual(configured.access_token_expire_minutes, 45)
        self.assertNotIn(strong_secret, repr(configured))
        self.assertNotIn(strong_secret, str(configured))

    def test_invalid_or_missing_production_jwt_settings_fail_cleanly(self) -> None:
        # Production requires explicit JWT_SECRET_KEY.
        with self.assertRaises(ValidationError):
            Settings(_env_file=None, app_env="production")

        # Empty, short, weak, or low-entropy secrets fail without echoing the secret.
        bad_secrets = [
            "",
            "   ",
            "short-secret",
            "a" * MIN_JWT_SECRET_LENGTH,
            "changeme",
            "your_jwt_secret_here",
        ]
        for bad in bad_secrets:
            with self.assertRaises(ValidationError) as ctx:
                Settings(_env_file=None, app_env="development", jwt_secret_key=bad)
            if len(bad.strip()) >= 8:
                self.assertNotIn(bad.strip(), ctx.exception.errors()[0]["msg"])

        for bad_alg in ("none", "HS1", "RS256", ""):
            with self.assertRaises(ValidationError):
                Settings(_env_file=None, app_env="development", jwt_algorithm=bad_alg)

        for bad_exp in (0, -5, 1441, True):
            with self.assertRaises(ValidationError):
                Settings(
                    _env_file=None,
                    app_env="development",
                    access_token_expire_minutes=bad_exp,  # type: ignore[arg-type]
                )

    def test_app_debug_defaults_and_non_dev_forcing_and_non_debug_500_hides_tracebacks(self) -> None:
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from app.main import create_app

        default_settings = Settings(_env_file=None)
        self.assertFalse(default_settings.app_debug)

        dev_debug_on = Settings(_env_file=None, app_env="development", app_debug=True)
        self.assertTrue(dev_debug_on.app_debug)

        strong_secret = secrets.token_urlsafe(48)
        for non_dev_env in ("production", "staging"):
            forced_off = Settings(
                _env_file=None,
                app_env=non_dev_env,
                app_debug=True,
                jwt_secret_key=strong_secret,
            )
            self.assertFalse(forced_off.app_debug)

        prod_settings = Settings(
            _env_file=None,
            app_env="production",
            app_debug=True,
            jwt_secret_key=strong_secret,
        )
        with patch("app.main.get_settings", return_value=prod_settings):
            app = create_app()
        self.assertFalse(app.debug)

        @app.get("/_test_unhandled_boom")
        def _boom() -> None:
            raise RuntimeError("sensitive internal traceback token XYZ")

        client = TestClient(app, raise_server_exceptions=False)
        resp = client.get("/_test_unhandled_boom")
        self.assertEqual(resp.status_code, 500)
        self.assertEqual(resp.text, "Internal Server Error")
        self.assertNotIn("sensitive internal traceback token XYZ", resp.text)
        self.assertNotIn("Traceback", resp.text)


class TestAuthDependenciesAvailability(unittest.TestCase):
    """Verify Argon2 password hashing and PyJWT encode/decode libraries work cleanly."""

    def test_argon2_password_hashing_and_pyjwt_round_trip(self) -> None:
        hasher = PasswordHash((Argon2Hasher(),))
        hashed = hasher.hash("correct-horse-battery-staple")
        self.assertTrue(hashed.startswith("$argon2"))
        self.assertTrue(hasher.verify("correct-horse-battery-staple", hashed))
        self.assertFalse(hasher.verify("wrong-password", hashed))
        with self.assertRaises(UnknownHashError):
            hasher.verify("anything", "!disabled-guest-account!")

        secret = secrets.token_urlsafe(32)
        payload = {
            "sub": str(uuid.uuid4()),
            "ver": 0,
            "exp": datetime.now(timezone.utc) + timedelta(minutes=30),
        }
        token = jwt.encode(payload, secret, algorithm="HS256")
        decoded = jwt.decode(token, secret, algorithms=["HS256"])
        self.assertEqual(decoded["sub"], payload["sub"])
        self.assertEqual(decoded["ver"], 0)


class TestUserAuthFoundationMigration(unittest.TestCase):
    """Verify migration c03b8e2d403b safely backfills existing users and downgrades cleanly."""

    def test_migration_structure_and_existing_user_backfill(self) -> None:
        alembic_ini = BACKEND_DIR / "alembic.ini"
        cfg = Config(str(alembic_ini))
        script_dir = ScriptDirectory.from_config(cfg)

        rev = script_dir.get_revision("c03b8e2d403b")
        self.assertIsNotNone(rev)
        self.assertEqual(rev.down_revision, "8a441b7a7554")

        with tempfile.TemporaryDirectory() as tmp_dir:
            sqlite_path = Path(tmp_dir) / "stage10_1_migration.db"
            db_cfg = Config(str(alembic_ini))
            db_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{sqlite_path}")

            alembic_command.upgrade(db_cfg, "8a441b7a7554")
            eng = create_db_engine(f"sqlite:///{sqlite_path}")
            try:
                existing_uid = uuid.uuid4().hex
                created_ts = datetime.now(timezone.utc).isoformat()
                with eng.begin() as conn:
                    conn.execute(
                        text(
                            "INSERT INTO users (id, email, password_hash, created_at) "
                            "VALUES (:id, :email, :pw, :created_at)"
                        ),
                        {
                            "id": existing_uid,
                            "email": "guest@retrieveiq.local",
                            "pw": "!disabled-guest-account!",
                            "created_at": created_ts,
                        },
                    )

                alembic_command.upgrade(db_cfg, "c03b8e2d403b")

                inspector = inspect(eng)
                user_cols = {col["name"]: col for col in inspector.get_columns("users")}
                for col_name in ("is_active", "role", "token_version"):
                    self.assertIn(col_name, user_cols)
                    self.assertFalse(user_cols[col_name]["nullable"])

                with eng.connect() as conn:
                    row = conn.execute(
                        text(
                            "SELECT email, is_active, role, token_version "
                            "FROM users WHERE id = :id"
                        ),
                        {"id": existing_uid},
                    ).mappings().one()
                    self.assertEqual(row["email"], "guest@retrieveiq.local")
                    self.assertEqual(bool(row["is_active"]), True)
                    self.assertEqual(row["role"], "user")
                    self.assertEqual(row["token_version"], 0)

                # Downgrade removes only the 3 newly added user columns and preserves user data.
                alembic_command.downgrade(db_cfg, "8a441b7a7554")
                reverted_cols = {col["name"] for col in inspect(eng).get_columns("users")}
                self.assertEqual(reverted_cols, {"id", "email", "password_hash", "created_at"})
                with eng.connect() as conn:
                    row_after = conn.execute(
                        text("SELECT email FROM users WHERE id = :id"),
                        {"id": existing_uid},
                    ).one()
                    self.assertEqual(row_after[0], "guest@retrieveiq.local")
            finally:
                eng.dispose()


if __name__ == "__main__":
    unittest.main()
