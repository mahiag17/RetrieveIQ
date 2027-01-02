"""FastAPI application entrypoint for RetrieveIQ."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.comparisons import router as comparisons_router
from app.api.conversations import router as conversations_router
from app.api.documents import router as documents_router
from app.api.evaluations import router as evaluations_router
from app.config import get_settings
from app.db.session import SessionLocal
from app.services.conversations import ConversationDatabaseError, harden_legacy_guest_user

logger = logging.getLogger(__name__)


def get_startup_db_session() -> Session:
    """Create a standalone synchronous database session for startup tasks."""
    return SessionLocal()


def _run_startup_guest_hardening() -> None:
    """Disable any pre-existing active legacy guest account once on startup."""
    db: Session | None = None
    try:
        db = get_startup_db_session()
        harden_legacy_guest_user(db)
    except (SQLAlchemyError, ConversationDatabaseError):
        if db is not None:
            db.rollback()
        logger.warning(
            "Startup legacy guest hardening failed to query the database; "
            "authentication guards continue rejecting guest accounts.",
            exc_info=True,
        )
    finally:
        if db is not None:
            db.close()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    @asynccontextmanager
    async def _lifespan(_app_instance: FastAPI) -> AsyncIterator[None]:
        _run_startup_guest_hardening()
        yield

    app = FastAPI(
        title=settings.app_name,
        description=(
            "Evidence-first research paper RAG API with exact page-level citations, "
            "document ingestion, LangGraph conversations, and evaluation results."
        ),
        debug=settings.app_debug,
        lifespan=_lifespan,
    )

    @app.exception_handler(ConversationDatabaseError)
    async def _handle_conversation_db_error(
        _request: Request,
        _exc: ConversationDatabaseError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "Conversation database service is unavailable."},
        )

    @app.get(
        "/health",
        tags=["health"],
        summary="Service liveness check",
    )
    async def health_check() -> dict[str, str]:
        """Return basic service liveness status."""
        return {"status": "ok"}

    app.include_router(auth_router)
    app.include_router(comparisons_router)
    app.include_router(documents_router)
    app.include_router(conversations_router)
    app.include_router(evaluations_router)
    app.include_router(chat_router)
    return app


app = create_app()
