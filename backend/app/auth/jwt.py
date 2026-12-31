"""JWT access token encoding and strict verification using PyJWT."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID

import jwt
from jwt import ExpiredSignatureError, InvalidTokenError

from app.config import Settings, get_settings

_ALLOWED_ALGORITHMS = frozenset({"HS256", "HS384", "HS512"})


class TokenValidationError(ValueError):
    """Raised when a JWT access token is missing, malformed, expired, or invalid."""


class TokenConfigurationError(RuntimeError):
    """Raised when JWT signing settings (e.g. JWT_SECRET_KEY) are missing."""


@dataclass(frozen=True)
class TokenPayload:
    """Validated claims extracted from a RetrieveIQ access token."""

    user_id: UUID
    token_version: int
    issued_at: int
    expires_at: int


def _resolve_jwt_config(settings: Settings | None) -> tuple[str, str, int]:
    resolved = settings if settings is not None else get_settings()
    try:
        secret = resolved.require_jwt_secret_key()
    except ValueError as exc:
        raise TokenConfigurationError(
            "Authentication service is not configured."
        ) from exc

    algorithm = resolved.jwt_algorithm.strip().upper()
    if algorithm not in _ALLOWED_ALGORITHMS:
        raise TokenConfigurationError("Unsupported JWT signing algorithm configured.")

    return secret, algorithm, int(resolved.access_token_expire_minutes)


def create_access_token(
    *,
    user_id: UUID,
    token_version: int,
    settings: Settings | None = None,
    expires_delta: timedelta | None = None,
) -> tuple[str, int]:
    """Create a signed JWT access token returning ``(token, expires_in_seconds)``."""
    if not isinstance(user_id, UUID):
        raise ValueError("user_id must be a UUID instance.")
    if isinstance(token_version, bool) or not isinstance(token_version, int) or token_version < 0:
        raise ValueError("token_version must be a non-negative integer.")

    secret, algorithm, default_minutes = _resolve_jwt_config(settings)
    lifetime = (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=default_minutes)
    )
    expires_in = int(lifetime.total_seconds())
    if expires_in <= 0:
        raise ValueError("Token lifetime must be positive.")

    now = datetime.now(timezone.utc)
    iat = int(now.timestamp())
    exp = int((now + lifetime).timestamp())
    claims = {
        "sub": str(user_id),
        "ver": token_version,
        "iat": iat,
        "exp": exp,
    }
    token = jwt.encode(claims, secret, algorithm=algorithm)
    return token, expires_in


def decode_access_token(
    token: str,
    *,
    settings: Settings | None = None,
) -> TokenPayload:
    """Decode and strictly verify a JWT access token against configured settings."""
    if not isinstance(token, str) or not token.strip():
        raise TokenValidationError("Invalid or expired authentication token.")

    raw_token = token.strip()
    secret, expected_algorithm, _ = _resolve_jwt_config(settings)

    try:
        header = jwt.get_unverified_header(raw_token)
    except InvalidTokenError as exc:
        raise TokenValidationError("Invalid or expired authentication token.") from exc

    header_alg = header.get("alg")
    if (
        not isinstance(header_alg, str)
        or header_alg.strip().upper() != expected_algorithm
    ):
        raise TokenValidationError("Invalid or expired authentication token.")

    try:
        decoded = jwt.decode(
            raw_token,
            secret,
            algorithms=[expected_algorithm],
            options={"require": ["sub", "ver", "iat", "exp"]},
        )
    except ExpiredSignatureError as exc:
        raise TokenValidationError("Authentication token has expired.") from exc
    except InvalidTokenError as exc:
        raise TokenValidationError("Invalid or expired authentication token.") from exc

    raw_sub = decoded.get("sub")
    if not isinstance(raw_sub, str):
        raise TokenValidationError("Invalid or expired authentication token.")
    try:
        user_id = UUID(raw_sub)
    except ValueError as exc:
        raise TokenValidationError("Invalid or expired authentication token.") from exc

    raw_ver = decoded.get("ver")
    if isinstance(raw_ver, bool) or not isinstance(raw_ver, int) or raw_ver < 0:
        raise TokenValidationError("Invalid or expired authentication token.")

    raw_iat = decoded.get("iat")
    raw_exp = decoded.get("exp")
    if (
        isinstance(raw_iat, bool)
        or not isinstance(raw_iat, (int, float))
        or isinstance(raw_exp, bool)
        or not isinstance(raw_exp, (int, float))
    ):
        raise TokenValidationError("Invalid or expired authentication token.")

    return TokenPayload(
        user_id=user_id,
        token_version=raw_ver,
        issued_at=int(raw_iat),
        expires_at=int(raw_exp),
    )
