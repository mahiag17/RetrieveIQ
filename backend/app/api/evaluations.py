"""Read-only Evaluation Results REST API endpoints for RetrieveIQ."""

from __future__ import annotations

from collections.abc import Mapping
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path as ApiPath, Query, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.api.schemas import (
    ErrorResponse,
    EvaluationQuestionItemResponse,
    EvaluationQuestionListResponse,
    EvaluationRunDetailResponse,
    EvaluationRunListItemResponse,
    EvaluationRunListResponse,
    EvaluationRunSummaryResponse,
)
from app.db.models import User
from app.db.session import get_db
from app.services.evaluations import (
    EvaluationDatabaseError,
    EvaluationNotFoundError,
    detect_run_format,
    get_evaluation_questions,
    get_evaluation_run,
    get_evaluation_summary,
    list_evaluation_runs,
)

router = APIRouter(prefix="/evaluations", tags=["evaluations"])


def _normalize_optional_filter(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"{field_name} must not be empty or whitespace-only.",
        )
    return stripped


@router.get(
    "",
    response_model=EvaluationRunListResponse,
    summary="List recorded evaluation runs",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        503: {"model": ErrorResponse, "description": "Database unavailable while listing evaluation runs."},
    },
)
def list_evaluations_endpoint(
    limit: int = Query(default=20, ge=1, le=100, description="Page size (1–100)."),
    offset: int = Query(default=0, ge=0, description="Number of evaluation runs to skip."),
    run_status: str | None = Query(
        default=None,
        alias="status",
        min_length=1,
        max_length=32,
        description="Optional run status filter (e.g., pending, running, completed, completed_with_errors, failed).",
    ),
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EvaluationRunListResponse:
    """Return a paginated list of evaluation runs without large per-question payloads."""
    normalized_status = _normalize_optional_filter(run_status, "status")
    try:
        items, total = list_evaluation_runs(
            db,
            limit=limit,
            offset=offset,
            status_filter=normalized_status,
        )
    except EvaluationDatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to list evaluation runs.",
        ) from exc

    return EvaluationRunListResponse(
        items=[EvaluationRunListItemResponse(**item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{run_id}",
    response_model=EvaluationRunDetailResponse,
    summary="Get full evaluation run details",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        404: {"model": ErrorResponse, "description": "Evaluation run not found."},
        503: {"model": ErrorResponse, "description": "Database unavailable while fetching evaluation run."},
    },
)
def get_evaluation_detail_endpoint(
    run_id: UUID = ApiPath(..., description="Evaluation run UUID."),
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EvaluationRunDetailResponse:
    """Return the complete stored EvaluationRun record including full metrics and config."""
    try:
        run = get_evaluation_run(db, run_id=run_id)
    except EvaluationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except EvaluationDatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to retrieve evaluation run.",
        ) from exc

    metrics = dict(run.metrics) if isinstance(run.metrics, Mapping) else {}
    config = metrics.get("config")
    return EvaluationRunDetailResponse(
        id=run.id,
        run_name=run.run_name,
        status=run.status,
        run_format=detect_run_format(metrics),
        created_at=run.created_at,
        config=dict(config) if isinstance(config, Mapping) else {},
        metrics=metrics,
    )


@router.get(
    "/{run_id}/summary",
    response_model=EvaluationRunSummaryResponse,
    summary="Get frontend-friendly evaluation summary",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        404: {"model": ErrorResponse, "description": "Evaluation run not found."},
        503: {"model": ErrorResponse, "description": "Database unavailable while fetching evaluation summary."},
    },
)
def get_evaluation_summary_endpoint(
    run_id: UUID = ApiPath(..., description="Evaluation run UUID."),
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EvaluationRunSummaryResponse:
    """Return aggregate Phase 6 methods or Phase 7 pipelines summary without per-question payloads."""
    try:
        summary = get_evaluation_summary(db, run_id=run_id)
    except EvaluationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except EvaluationDatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to retrieve evaluation summary.",
        ) from exc

    return EvaluationRunSummaryResponse(**summary)


@router.get(
    "/{run_id}/questions",
    response_model=EvaluationQuestionListResponse,
    summary="Get paginated per-question evaluation results",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        404: {"model": ErrorResponse, "description": "Evaluation run not found."},
        503: {"model": ErrorResponse, "description": "Database unavailable while fetching per-question results."},
    },
)
def get_evaluation_questions_endpoint(
    run_id: UUID = ApiPath(..., description="Evaluation run UUID."),
    limit: int = Query(default=20, ge=1, le=100, description="Page size (1–100)."),
    offset: int = Query(default=0, ge=0, description="Number of question items to skip."),
    pipeline: str | None = Query(
        default=None,
        min_length=1,
        max_length=64,
        description="Optional Phase 7 pipeline filter (e.g., no_agent, agent).",
    ),
    method: str | None = Query(
        default=None,
        min_length=1,
        max_length=64,
        description="Optional Phase 6 retrieval method filter (e.g., bm25, dense, hybrid, hybrid_rerank).",
    ),
    is_answerable: bool | None = Query(
        default=None,
        description="Optional filter for answerable (true) vs unanswerable (false) questions.",
    ),
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EvaluationQuestionListResponse:
    """Return paginated per-question results when stored, or a documented availability notice."""
    normalized_pipeline = _normalize_optional_filter(pipeline, "pipeline")
    normalized_method = _normalize_optional_filter(method, "method")
    try:
        payload = get_evaluation_questions(
            db,
            run_id=run_id,
            limit=limit,
            offset=offset,
            pipeline_filter=normalized_pipeline,
            method_filter=normalized_method,
            is_answerable=is_answerable,
        )
    except EvaluationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except EvaluationDatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to retrieve per-question evaluation results.",
        ) from exc

    return EvaluationQuestionListResponse(
        run_id=payload["run_id"],
        run_name=payload["run_name"],
        status=payload["status"],
        run_format=payload["run_format"],
        available=payload["available"],
        message=payload["message"],
        items=[EvaluationQuestionItemResponse(**item) for item in payload["items"]],
        total=payload["total"],
        limit=payload["limit"],
        offset=payload["offset"],
    )
