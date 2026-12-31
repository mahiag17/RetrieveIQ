"""Authentication REST API endpoints for user registration, login, and profile."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.api.schemas import (
    AuthLoginRequest,
    AuthRegisterRequest,
    AuthTokenResponse,
    ErrorResponse,
    UserPublicResponse,
)
from app.config import Settings, get_settings
from app.db.models import User
from app.db.session import get_db
from app.services.auth import (
    AuthConfigurationError,
    AuthDatabaseError,
    AuthValidationError,
    DuplicateEmailError,
    InvalidCredentialsError,
    authenticate_user,
    register_user,
    serialize_user_public,
)

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
    responses={
        409: {"model": ErrorResponse, "description": "Email address is already registered."},
        422: {"model": ErrorResponse, "description": "Invalid email format or password policy violation."},
        503: {"model": ErrorResponse, "description": "Authentication service or database unavailable."},
    },
)
def register_endpoint(
    payload: AuthRegisterRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthTokenResponse:
    """Create a new active user with role 'user' and return a bearer access token."""
    try:
        result = register_user(
            db,
            email=payload.email,
            password=payload.password,
            settings=settings,
        )
    except AuthValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except DuplicateEmailError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (AuthConfigurationError, AuthDatabaseError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return AuthTokenResponse(
        access_token=result["access_token"],
        token_type=result["token_type"],
        expires_in=result["expires_in"],
        user=UserPublicResponse(**result["user"]),
    )


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    summary="Authenticate with email and password",
    responses={
        401: {"model": ErrorResponse, "description": "Invalid email or password."},
        503: {"model": ErrorResponse, "description": "Authentication service or database unavailable."},
    },
)
def login_endpoint(
    payload: AuthLoginRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthTokenResponse:
    """Verify credentials and issue a bearer JWT access token."""
    try:
        result = authenticate_user(
            db,
            email=payload.email,
            password=payload.password,
            settings=settings,
        )
    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except (AuthConfigurationError, AuthDatabaseError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return AuthTokenResponse(
        access_token=result["access_token"],
        token_type=result["token_type"],
        expires_in=result["expires_in"],
        user=UserPublicResponse(**result["user"]),
    )


@router.get(
    "/me",
    response_model=UserPublicResponse,
    summary="Return the currently authenticated user's profile",
    responses={
        401: {"model": ErrorResponse, "description": "Missing, expired, invalid, or revoked bearer token."},
        503: {"model": ErrorResponse, "description": "Authentication service or database unavailable."},
    },
)
def get_me_endpoint(
    current_user: User = Depends(get_current_user),
) -> UserPublicResponse:
    """Return safe public fields for the authenticated bearer-token user."""
    return UserPublicResponse(**serialize_user_public(current_user))
