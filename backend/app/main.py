"""FastAPI application entrypoint for RetrieveIQ."""

from fastapi import FastAPI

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

    return app


app = create_app()
