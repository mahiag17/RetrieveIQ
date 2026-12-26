"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Typed application settings for RetrieveIQ."""

    app_name: str = "RetrieveIQ"
    app_env: str = "development"
    app_debug: bool = True
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "retrieveiq"
    postgres_user: str = "retrieveiq"
    postgres_password: str = "retrieveiq_dev_password"

    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_grpc_port: int = 6334
    qdrant_collection_name: str = "retrieveiq_chunks"

    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    embedding_batch_size: int = 32
    embedding_device: str = "cpu"
    embedding_normalize: bool = True
    embedding_query_prefix: str = (
        "Represent this sentence for searching relevant passages: "
    )

    gemini_api_key: str | None = None
    gemini_model_name: str = "gemini-2.5-flash"
    gemini_timeout_seconds: float = 30.0

    retrieval_top_k: int = 5
    retrieval_max_top_k: int = 20

    upload_dir: str = "backend/data/uploads"
    max_upload_size_bytes: int = 50 * 1024 * 1024

    model_config = SettingsConfigDict(
        env_file=ENV_FILE if ENV_FILE.exists() else ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def database_url(self) -> str:
        """Return the PostgreSQL connection string."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def qdrant_url(self) -> str:
        """Return the Qdrant HTTP endpoint URL."""
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def resolved_upload_dir(self) -> Path:
        """Return the resolved directory path used to store uploaded PDFs."""
        path = Path(self.upload_dir)
        if not path.is_absolute():
            return (PROJECT_ROOT / path).resolve()
        return path.resolve()


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
