"""FastAPI application entrypoint for RetrieveIQ."""

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.config import get_settings


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        debug=settings.app_debug,
    )

    @app.get("/health", tags=["health"])
    async def health_check() -> dict[str, str]:
        """Return basic service liveness status."""
        return {"status": "ok"}

    app.include_router(chat_router)
    return app


app = create_app()
