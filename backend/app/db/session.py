"""PostgreSQL engine, session factory, and FastAPI dependency helpers."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a configured SQLAlchemy engine using project settings."""
    url = database_url or get_settings().database_url
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Database URL must be a non-empty string.")

    engine_kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if not url.startswith("sqlite"):
        engine_kwargs.update({"pool_size": 5, "max_overflow": 10})

    return create_engine(url, **engine_kwargs)


engine: Engine = create_db_engine()
SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
    class_=Session,
)


def get_db() -> Generator[Session, None, None]:
    """Yield a database session for FastAPI request handlers."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Context manager providing a transactional database session for scripts/services."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_database_connection(target_engine: Engine | None = None) -> bool:
    """Verify database connectivity by executing a lightweight SELECT 1 query."""
    active_engine = target_engine or engine
    try:
        with active_engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError:
        return False
