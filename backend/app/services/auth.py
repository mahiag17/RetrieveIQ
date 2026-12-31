"""Authentication service coordinating user registration, login, and safe serialization."""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.auth.jwt import TokenConfigurationError, create_access_token
from app.auth.passwords import (
    PasswordValidationError,
    hash_password,
    verify_password,
    verify_password_constant_time_fallback,
)
from app.config import Settings
from app.db.models import User

_EMAIL_RE = re.compile(r"^[^@\s<>()\[\],;:\"']+@[^@\s<>()\[\],;:\"']+\.[^@\s<>()\[\],;:\"']+$")
GENERIC_LOGIN_ERROR = "Invalid email or password."


class AuthServiceError(RuntimeError):
    """Base error for authentication service operations."""


class AuthValidationError(AuthServiceError, ValueError):
    """Raised when registration or login inputs violate policy."""


class DuplicateEmailError(AuthServiceError):
    """Raised when registering an already-registered email address."""


class InvalidCredentialsError(AuthServiceError):
    """Raised on failed authentication without disclosing account state."""


class AuthConfigurationError(AuthServiceError):
    """Raised when JWT signing configuration is missing or invalid."""


class AuthDatabaseError(AuthServiceError):
    """Raised when PostgreSQL persistence fails cleanly after rollback."""


def normalize_email(raw_email: str) -> str:
    """Trim, lowercase, and validate email format consistently."""
    if not isinstance(raw_email, str):
        raise AuthValidationError("Email must be a string.")
    normalized = raw_email.strip().lower()
    if (
        not normalized
        or len(normalized) > 320
        or not _EMAIL_RE.fullmatch(normalized)
        or ".." in normalized
    ):
        raise AuthValidationError("Enter a valid email address.")
    local, domain = normalized.split("@", 1)
    if not local or not domain or domain.startswith(".") or domain.endswith("."):
        raise AuthValidationError("Enter a valid email address.")
    return normalized


def serialize_user_public(user: User) -> dict[str, Any]:
    """Serialize safe public user fields (never exposes password_hash or token_version)."""
    return {
        "id": user.id,
        "email": user.email,
        "is_active": bool(user.is_active),
        "role": user.role,
        "created_at": user.created_at,
    }


def register_user(
    db: Session,
    *,
    email: str,
    password: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Register an active ``user`` account with Argon2 hash and return access token payload."""
    normalized_email = normalize_email(email)
    try:
        password_hash = hash_password(password)
    except PasswordValidationError as exc:
        raise AuthValidationError(str(exc)) from exc

    # Ensure JWT signing configuration is ready before persisting the user row.
    try:
        resolved_settings = settings
        if resolved_settings is not None:
            resolved_settings.require_jwt_secret_key()
        else:
            from app.config import get_settings

            resolved_settings = get_settings()
            resolved_settings.require_jwt_secret_key()
    except ValueError as exc:
        raise AuthConfigurationError("Authentication service is not configured.") from exc

    try:
        existing = db.execute(
            select(User).where(User.email == normalized_email)
        ).scalar_one_or_none()
    except SQLAlchemyError as exc:
        db.rollback()
        raise AuthDatabaseError("Failed to verify email uniqueness.") from exc

    if existing is not None:
        raise DuplicateEmailError("An account with this email address already exists.")

    user = User(
        email=normalized_email,
        password_hash=password_hash,
        is_active=True,
        role="user",
        token_version=0,
    )
    try:
        db.add(user)
        db.commit()
        db.refresh(user)
    except IntegrityError as exc:
        db.rollback()
        raise DuplicateEmailError("An account with this email address already exists.") from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise AuthDatabaseError("Failed to create user account.") from exc

    try:
        access_token, expires_in = create_access_token(
            user_id=user.id,
            token_version=user.token_version,
            settings=resolved_settings,
        )
    except TokenConfigurationError as exc:
        raise AuthConfigurationError("Authentication service is not configured.") from exc

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "user": serialize_user_public(user),
    }


def authenticate_user(
    db: Session,
    *,
    email: str,
    password: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Verify credentials safely and issue a JWT access token on success."""
    if not isinstance(email, str) or not email.strip() or not isinstance(password, str) or not password:
        verify_password_constant_time_fallback("")
        raise InvalidCredentialsError(GENERIC_LOGIN_ERROR)

    normalized_email = email.strip().lower()
    try:
        user = db.execute(
            select(User).where(User.email == normalized_email)
        ).scalar_one_or_none()
    except SQLAlchemyError as exc:
        db.rollback()
        raise AuthDatabaseError("Failed to query user account.") from exc

    if user is None:
        verify_password_constant_time_fallback(password)
        raise InvalidCredentialsError(GENERIC_LOGIN_ERROR)

    if not isinstance(user.password_hash, str) or not user.password_hash.startswith("$argon2"):
        verify_password_constant_time_fallback(password)
        raise InvalidCredentialsError(GENERIC_LOGIN_ERROR)

    password_valid = verify_password(password, user.password_hash)
    if not password_valid or not user.is_active:
        raise InvalidCredentialsError(GENERIC_LOGIN_ERROR)

    try:
        access_token, expires_in = create_access_token(
            user_id=user.id,
            token_version=user.token_version,
            settings=settings,
        )
    except TokenConfigurationError as exc:
        raise AuthConfigurationError("Authentication service is not configured.") from exc

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "user": serialize_user_public(user),
    }
