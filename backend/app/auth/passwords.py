"""Argon2 password hashing and safe verification helpers for RetrieveIQ."""

from __future__ import annotations

from pwdlib import PasswordHash
from pwdlib.exceptions import HashVerificationError, UnknownHashError
from pwdlib.hashers.argon2 import Argon2Hasher

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128

_PASSWORD_HASHER = PasswordHash((Argon2Hasher(),))
# Precomputed Argon2 hash used only to equalize login timing on unknown/legacy accounts.
_DUMMY_ARGON2_HASH = _PASSWORD_HASHER.hash("retrieveiq-timing-dummy-password")


class PasswordValidationError(ValueError):
    """Raised when a candidate password fails policy validation."""


def validate_password_strength(password: str) -> str:
    """Validate minimum/maximum password length without modifying passphrases."""
    if not isinstance(password, str) or not password or not password.strip():
        raise PasswordValidationError("Password must not be empty or whitespace-only.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise PasswordValidationError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
        )
    if len(password) > MAX_PASSWORD_LENGTH:
        raise PasswordValidationError(
            f"Password must not exceed {MAX_PASSWORD_LENGTH} characters."
        )
    return password


def hash_password(password: str) -> str:
    """Validate and hash a plaintext password using Argon2."""
    validated = validate_password_strength(password)
    return _PASSWORD_HASHER.hash(validated)


def verify_password(plain_password: str, password_hash: str | None) -> bool:
    """Verify ``plain_password`` against an Argon2 hash, safely rejecting invalid hashes."""
    if (
        not isinstance(plain_password, str)
        or not plain_password
        or not isinstance(password_hash, str)
        or not password_hash.strip()
        or not password_hash.isascii()
    ):
        return False
    if len(plain_password) > MAX_PASSWORD_LENGTH:
        return False
    try:
        return bool(_PASSWORD_HASHER.verify(plain_password, password_hash))
    except (UnknownHashError, HashVerificationError):
        # Safely reject legacy placeholders (e.g. '!disabled-guest-account!')
        # as well as malformed, truncated, or invalid-parameter Argon2 hashes.
        return False


def verify_password_constant_time_fallback(plain_password: str) -> None:
    """Run dummy Argon2 verification work to reduce login timing side channels."""
    candidate = (
        plain_password
        if isinstance(plain_password, str) and 0 < len(plain_password) <= MAX_PASSWORD_LENGTH
        else "invalid-fallback-password"
    )
    try:
        _PASSWORD_HASHER.verify(candidate, _DUMMY_ARGON2_HASH)
    except UnknownHashError:
        pass
