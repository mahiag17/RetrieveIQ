"""FastAPI application entrypoint for RetrieveIQ."""

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.conversations import router as conversations_router
from app.api.documents import router as documents_router
from app.api.evaluations import router as evaluations_router
from app.config import get_settings
from app.services.conversations import ConversationDatabaseError


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        description=(
            "Evidence-first research paper RAG API with exact page-level citations, "
            "document ingestion, LangGraph conversations, and evaluation results."
        ),
        debug=settings.app_debug,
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
    app.include_router(documents_router)
    app.include_router(conversations_router)
    app.include_router(evaluations_router)
    app.include_router(chat_router)
    return app


app = create_app()
