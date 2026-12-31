"""Shared tenant-isolation validation and SQLAlchemy visibility predicates."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any

from qdrant_client.http import models as qmodels
from sqlalchemy import and_, or_

from app.db.models import Document


class MissingTenantContextError(ValueError):
    """Raised when a user-scoped retrieval or agent call lacks valid user identity."""


def parse_tenant_user_id(user_id: uuid.UUID | str | None) -> uuid.UUID:
    """Validate and normalize an authenticated user UUID, failing closed if missing."""
    if isinstance(user_id, uuid.UUID):
        return user_id
    if isinstance(user_id, str):
        cleaned = user_id.strip()
        if not cleaned:
            raise MissingTenantContextError(
                "Authenticated user_id is required for tenant-scoped retrieval."
            )
        try:
            return uuid.UUID(cleaned)
        except ValueError as exc:
            raise MissingTenantContextError(
                f"Invalid tenant user_id format: {user_id!r}."
            ) from exc
    if user_id is None:
        raise MissingTenantContextError(
            "Authenticated user_id is required for tenant-scoped retrieval."
        )
    raise MissingTenantContextError(
        f"Authenticated user_id must be a UUID or UUID string, got {type(user_id).__name__}."
    )


def document_access_filter(user_id: uuid.UUID | str) -> Any:
    """Return SQLAlchemy predicate permitting caller's private docs or shared benchmarks."""
    resolved_uid = parse_tenant_user_id(user_id)
    return or_(
        Document.user_id == resolved_uid,
        and_(Document.is_shared.is_(True), Document.user_id.is_(None)),
    )


def shared_document_filter() -> Any:
    """Return SQLAlchemy predicate permitting only shared read-only benchmark docs."""
    return and_(Document.is_shared.is_(True), Document.user_id.is_(None))


def _validate_condition(cond: Any) -> None:
    """Validate that a single Qdrant filter condition uses supported semantics."""
    if isinstance(cond, qmodels.Filter):
        validate_qdrant_filter(cond)
        return
    if isinstance(cond, (qmodels.IsNullCondition, qmodels.IsEmptyCondition)):
        return
    if isinstance(cond, qmodels.FieldCondition):
        for unsupported in ("geo_bounding_box", "geo_radius", "geo_polygon", "values_count"):
            if getattr(cond, unsupported, None) is not None:
                raise ValueError(
                    f"Unsupported query_filter FieldCondition sub-clause: {unsupported!r}."
                )
        has_supported = any(
            getattr(cond, field_name, None) is not None
            for field_name in ("match", "range", "is_null", "is_empty")
        )
        if not has_supported:
            raise ValueError(
                f"query_filter FieldCondition for key {cond.key!r} specifies no supported predicate."
            )
        if cond.match is not None and not isinstance(
            cond.match,
            (qmodels.MatchValue, qmodels.MatchAny, qmodels.MatchExcept),
        ):
            raise ValueError(
                f"Unsupported query_filter match type: {type(cond.match).__name__}."
            )
        if cond.range is not None and not isinstance(cond.range, qmodels.Range):
            raise ValueError(
                f"Unsupported query_filter range type: {type(cond.range).__name__}."
            )
        return
    raise ValueError(
        f"Unsupported query_filter condition type: {type(cond).__name__}."
    )


def validate_qdrant_filter(query_filter: Any | None) -> qmodels.Filter | None:
    """Validate a Qdrant Filter so neither BM25 nor dense paths silently ignore restrictions."""
    if query_filter is None:
        return None
    if not isinstance(query_filter, qmodels.Filter):
        raise ValueError(
            f"query_filter must be a qdrant_client Filter, got {type(query_filter).__name__}."
        )
    for group in (query_filter.must, query_filter.should, query_filter.must_not):
        if group:
            for cond in group:
                _validate_condition(cond)
    if query_filter.min_should is not None:
        if not query_filter.min_should.conditions:
            raise ValueError("query_filter min_should requires non-empty conditions.")
        for cond in query_filter.min_should.conditions:
            _validate_condition(cond)
    return query_filter


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    return bool(actual == expected)


def _is_missing_or_null(payload: Mapping[str, Any], key: str) -> bool:
    return key not in payload or payload[key] is None


def _is_empty_value(payload: Mapping[str, Any], key: str) -> bool:
    if _is_missing_or_null(payload, key):
        return True
    val = payload[key]
    return isinstance(val, (str, list, tuple, dict, set)) and len(val) == 0


def _eval_field_condition(payload: Mapping[str, Any], cond: qmodels.FieldCondition) -> bool:
    key = cond.key
    val = payload.get(key)

    if cond.is_null is not None:
        if _is_missing_or_null(payload, key) != bool(cond.is_null):
            return False

    if cond.is_empty is not None:
        if _is_empty_value(payload, key) != bool(cond.is_empty):
            return False

    if cond.match is not None:
        if _is_missing_or_null(payload, key):
            return False
        if isinstance(cond.match, qmodels.MatchValue):
            if not _values_equal(val, cond.match.value):
                return False
        elif isinstance(cond.match, qmodels.MatchAny):
            if not any(_values_equal(val, item) for item in cond.match.any):
                return False
        elif isinstance(cond.match, qmodels.MatchExcept):
            if any(_values_equal(val, item) for item in cond.match.except_):
                return False
        else:
            raise ValueError(
                f"Unsupported query_filter match type: {type(cond.match).__name__}."
            )

    if cond.range is not None:
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
        numeric_val = float(val)
        rng = cond.range
        if rng.lt is not None and not (numeric_val < float(rng.lt)):
            return False
        if rng.lte is not None and not (numeric_val <= float(rng.lte)):
            return False
        if rng.gt is not None and not (numeric_val > float(rng.gt)):
            return False
        if rng.gte is not None and not (numeric_val >= float(rng.gte)):
            return False

    return True


def _eval_condition(payload: Mapping[str, Any], cond: Any) -> bool:
    if isinstance(cond, qmodels.Filter):
        return matches_qdrant_filter(payload, cond)
    if isinstance(cond, qmodels.FieldCondition):
        return _eval_field_condition(payload, cond)
    if isinstance(cond, qmodels.IsNullCondition):
        return _is_missing_or_null(payload, cond.is_null.key)
    if isinstance(cond, qmodels.IsEmptyCondition):
        return _is_empty_value(payload, cond.is_empty.key)
    raise ValueError(
        f"Unsupported query_filter condition type: {type(cond).__name__}."
    )


def matches_qdrant_filter(
    payload: Mapping[str, Any],
    query_filter: qmodels.Filter | None,
) -> bool:
    """Evaluate a validated Qdrant ``Filter`` deterministically against payload metadata."""
    if query_filter is None:
        return True
    if query_filter.must:
        for cond in query_filter.must:
            if not _eval_condition(payload, cond):
                return False
    if query_filter.should:
        if not any(_eval_condition(payload, cond) for cond in query_filter.should):
            return False
    if query_filter.must_not:
        for cond in query_filter.must_not:
            if _eval_condition(payload, cond):
                return False
    if query_filter.min_should is not None:
        matched_count = sum(
            1 for cond in query_filter.min_should.conditions if _eval_condition(payload, cond)
        )
        if matched_count < int(query_filter.min_should.min_count):
            return False
    return True
