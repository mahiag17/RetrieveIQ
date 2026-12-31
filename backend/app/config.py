"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

MIN_JWT_SECRET_LENGTH = 32
_DEV_OR_TEST_ENVS = frozenset({"development", "dev", "test", "testing", "local"})
_ALLOWED_JWT_ALGORITHMS = frozenset({"HS256", "HS384", "HS512"})
_WEAK_JWT_SECRETS = frozenset(
    {
        "secret",
        "changeme",
        "change_me",
        "change_me_in_production",
        "password",
        "default",
        "jwt_secret",
        "jwt_secret_key",
        "your_jwt_secret_here",
    }
)


class Settings(BaseSettings):
    """Typed application settings for RetrieveIQ."""

    app_name: str = "RetrieveIQ"
    app_env: str = "development"
    app_debug: bool = False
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

    jwt_secret_key: SecretStr | None = None
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30

    model_config = SettingsConfigDict(
        env_file=ENV_FILE if ENV_FILE.exists() else ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("jwt_secret_key", mode="after")
    @classmethod
    def _validate_jwt_secret_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        stripped = value.get_secret_value().strip()
        if not stripped:
            raise ValueError("JWT_SECRET_KEY must not be empty or whitespace-only.")
        if len(stripped) < MIN_JWT_SECRET_LENGTH:
            raise ValueError(
                f"JWT_SECRET_KEY must be at least {MIN_JWT_SECRET_LENGTH} characters long."
            )
        lowered = stripped.lower()
        if lowered in _WEAK_JWT_SECRETS or len(set(stripped)) < 8:
            raise ValueError(
                "JWT_SECRET_KEY is too weak; provide a high-entropy random secret."
            )
        return SecretStr(stripped)

    @field_validator("jwt_algorithm")
    @classmethod
    def _validate_jwt_algorithm(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in _ALLOWED_JWT_ALGORITHMS:
            raise ValueError(
                f"Unsupported JWT_ALGORITHM; allowed values are: {sorted(_ALLOWED_JWT_ALGORITHMS)}."
            )
        return normalized

    @field_validator("access_token_expire_minutes", mode="before")
    @classmethod
    def _reject_bool_expire_minutes(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("ACCESS_TOKEN_EXPIRE_MINUTES must be an integer, not a boolean.")
        return value

    @field_validator("access_token_expire_minutes")
    @classmethod
    def _validate_access_token_expire_minutes(cls, value: int) -> int:
        if value < 1 or value > 1440:
            raise ValueError("ACCESS_TOKEN_EXPIRE_MINUTES must be between 1 and 1440.")
        return value

    @model_validator(mode="after")
    def _enforce_safe_debug_setting(self) -> "Settings":
        env_name = self.app_env.strip().lower()
        if env_name not in _DEV_OR_TEST_ENVS and self.app_debug:
            self.app_debug = False
        return self

    @model_validator(mode="after")
    def _require_jwt_secret_outside_dev_or_test(self) -> "Settings":
        env_name = self.app_env.strip().lower()
        if env_name not in _DEV_OR_TEST_ENVS and self.jwt_secret_key is None:
            raise ValueError(
                "JWT_SECRET_KEY must be explicitly configured when APP_ENV is not development/test."
            )
        return self

    def require_jwt_secret_key(self) -> str:
        """Return the configured JWT signing secret or fail clearly if unset."""
        if self.jwt_secret_key is None:
            raise ValueError(
                "JWT_SECRET_KEY must be configured before issuing or verifying tokens."
            )
        secret_value = self.jwt_secret_key.get_secret_value()
        if not secret_value:
            raise ValueError(
                "JWT_SECRET_KEY must be configured before issuing or verifying tokens."
            )
        return secret_value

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
