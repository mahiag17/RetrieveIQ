"""Read-only evaluation run query and Phase 6/7 compatibility service."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from sqlalchemy import case, cast, func, literal, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import EvaluationRun

UNAVAILABLE_QUESTIONS_MESSAGE_PHASE6 = (
    "Per-question results are not stored for this Phase 6 evaluation run."
)
UNAVAILABLE_QUESTIONS_MESSAGE_GENERIC = (
    "Per-question results are not available for this evaluation run."
)


class EvaluationServiceError(RuntimeError):
    """Base exception for read-only evaluation query errors."""


class EvaluationNotFoundError(EvaluationServiceError):
    """Raised when an evaluation run ID does not exist."""


class EvaluationDatabaseError(EvaluationServiceError):
    """Raised when querying PostgreSQL evaluation_runs fails."""


def detect_run_format(metrics: Mapping[str, Any] | None) -> str:
    """Classify a stored metrics payload as 'phase6', 'phase7', or 'unknown'."""
    if not isinstance(metrics, Mapping):
        return "unknown"

    if isinstance(metrics.get("pipelines"), Mapping):
        return "phase7"
    if isinstance(metrics.get("methods"), Mapping):
        return "phase6"

    phase_val = metrics.get("phase")
    if isinstance(phase_val, str) and "phase7" in phase_val.lower():
        return "phase7"
    if "paired_comparison" in metrics or "per_question" in metrics:
        return "phase7"

    config_val = metrics.get("config")
    if isinstance(config_val, Mapping) and "methods" in config_val:
        return "phase6"
    return "unknown"


def _is_postgresql(db: Session) -> bool:
    bind = db.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def _extract_method_names(metrics: Mapping[str, Any]) -> list[str]:
    methods = metrics.get("methods")
    if isinstance(methods, Mapping):
        return [str(k) for k in methods.keys()]
    config = metrics.get("config")
    if isinstance(config, Mapping) and isinstance(config.get("methods"), list):
        return [str(m) for m in config["methods"]]
    return []


def _extract_pipeline_names(metrics: Mapping[str, Any]) -> list[str]:
    pipelines = metrics.get("pipelines")
    if isinstance(pipelines, Mapping):
        return [str(k) for k in pipelines.keys()]
    return []


def _metrics_has_per_question(metrics: Mapping[str, Any] | None) -> bool:
    if not isinstance(metrics, Mapping):
        return False

    top_pq = metrics.get("per_question")
    if isinstance(top_pq, list) and len(top_pq) > 0:
        return True

    pipelines = metrics.get("pipelines")
    if isinstance(pipelines, Mapping):
        for p_entry in pipelines.values():
            if isinstance(p_entry, Mapping):
                p_pq = p_entry.get("per_question")
                if isinstance(p_pq, list) and len(p_pq) > 0:
                    return True

    methods = metrics.get("methods")
    if isinstance(methods, Mapping):
        for m_entry in methods.values():
            if isinstance(m_entry, Mapping):
                m_pq = m_entry.get("per_question")
                if isinstance(m_pq, list) and len(m_pq) > 0:
                    return True
                unans = m_entry.get("unanswerable_diagnostics")
                if isinstance(unans, Mapping):
                    u_pq = unans.get("per_question")
                    if isinstance(u_pq, list) and len(u_pq) > 0:
                        return True

    return False


def _build_list_item_from_metrics(
    *,
    run_id: uuid.UUID,
    run_name: str,
    status: str,
    created_at: datetime,
    metrics: Mapping[str, Any] | None,
) -> dict[str, Any]:
    safe_metrics = metrics if isinstance(metrics, Mapping) else {}
    config = safe_metrics.get("config")
    counts = safe_metrics.get("counts")
    corpus = safe_metrics.get("corpus")
    evaluated_at = safe_metrics.get("evaluated_at")
    phase = safe_metrics.get("phase")
    schema_version = safe_metrics.get("schema_version")

    return {
        "id": run_id,
        "run_name": run_name,
        "status": status,
        "run_format": detect_run_format(safe_metrics),
        "phase": str(phase) if isinstance(phase, str) else None,
        "schema_version": str(schema_version) if isinstance(schema_version, str) else None,
        "evaluated_at": str(evaluated_at) if isinstance(evaluated_at, str) else None,
        "created_at": created_at,
        "config": dict(config) if isinstance(config, Mapping) else {},
        "methods": _extract_method_names(safe_metrics),
        "pipelines": _extract_pipeline_names(safe_metrics),
        "counts": dict(counts) if isinstance(counts, Mapping) else None,
        "corpus": dict(corpus) if isinstance(corpus, Mapping) else None,
        "has_paired_comparison": isinstance(safe_metrics.get("paired_comparison"), Mapping),
        "has_per_question": _metrics_has_per_question(safe_metrics),
    }


def _strip_phase6_method_summary(method_key: str, raw_entry: Any) -> dict[str, Any]:
    if not isinstance(raw_entry, Mapping):
        return {"method": method_key}

    cleaned: dict[str, Any] = {}
    for key, val in raw_entry.items():
        if key == "per_question":
            continue
        if key == "unanswerable_diagnostics" and isinstance(val, Mapping):
            cleaned[key] = {
                uk: uv for uk, uv in val.items() if uk != "per_question"
            }
        else:
            cleaned[key] = val

    cleaned.setdefault("method", method_key)
    return cleaned


def _strip_phase7_pipeline_summary(pipeline_key: str, raw_entry: Any) -> dict[str, Any]:
    if not isinstance(raw_entry, Mapping):
        return {"pipeline": pipeline_key}

    cleaned: dict[str, Any] = {
        key: val for key, val in raw_entry.items() if key != "per_question"
    }
    cleaned.setdefault("pipeline", pipeline_key)
    return cleaned


def build_evaluation_summary_payload(
    *,
    run_id: uuid.UUID,
    run_name: str,
    status: str,
    created_at: datetime,
    metrics: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build a compact frontend-friendly summary preserving Phase 6 vs Phase 7 structure."""
    safe_metrics = metrics if isinstance(metrics, Mapping) else {}
    run_format = detect_run_format(safe_metrics)

    raw_methods = safe_metrics.get("methods")
    methods_summary: dict[str, dict[str, Any]] | None = None
    if isinstance(raw_methods, Mapping):
        methods_summary = {
            str(method_key): _strip_phase6_method_summary(str(method_key), entry)
            for method_key, entry in raw_methods.items()
        }

    raw_pipelines = safe_metrics.get("pipelines")
    pipelines_summary: dict[str, dict[str, Any]] | None = None
    if isinstance(raw_pipelines, Mapping):
        pipelines_summary = {
            str(pipe_key): _strip_phase7_pipeline_summary(str(pipe_key), entry)
            for pipe_key, entry in raw_pipelines.items()
        }

    paired_raw = safe_metrics.get("paired_comparison")
    paired_comparison = dict(paired_raw) if isinstance(paired_raw, Mapping) else None

    known_top_keys = {
        "schema_version",
        "phase",
        "evaluation_run_id",
        "run_name",
        "run_status",
        "evaluated_at",
        "benchmark_version",
        "benchmark_sha256",
        "qrels_sha256",
        "qrels_reviewed",
        "corpus",
        "counts",
        "warmup",
        "config",
        "methods",
        "pipelines",
        "paired_comparison",
        "per_question",
        "error",
    }
    extra_metrics = {
        str(k): v for k, v in safe_metrics.items() if k not in known_top_keys
    }

    def _opt_str(key: str) -> str | None:
        val = safe_metrics.get(key)
        return str(val) if isinstance(val, str) else None

    def _opt_dict(key: str) -> dict[str, Any] | None:
        val = safe_metrics.get(key)
        return dict(val) if isinstance(val, Mapping) else None

    qrels_rev = safe_metrics.get("qrels_reviewed")
    return {
        "id": run_id,
        "run_name": run_name,
        "status": status,
        "run_format": run_format,
        "phase": _opt_str("phase"),
        "run_status": _opt_str("run_status"),
        "schema_version": _opt_str("schema_version"),
        "evaluated_at": _opt_str("evaluated_at"),
        "created_at": created_at,
        "benchmark_version": _opt_str("benchmark_version"),
        "benchmark_sha256": _opt_str("benchmark_sha256"),
        "qrels_sha256": _opt_str("qrels_sha256"),
        "qrels_reviewed": bool(qrels_rev) if isinstance(qrels_rev, bool) else None,
        "corpus": _opt_dict("corpus"),
        "counts": _opt_dict("counts"),
        "warmup": _opt_dict("warmup"),
        "config": _opt_dict("config") or {},
        "methods": methods_summary,
        "pipelines": pipelines_summary,
        "paired_comparison": paired_comparison,
        "error": _opt_dict("error"),
        "extra_metrics": extra_metrics,
    }


def list_evaluation_runs(
    db: Session,
    *,
    limit: int = 20,
    offset: int = 0,
    status_filter: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Return paginated evaluation run summaries without transferring large per-question payloads."""
    try:
        count_stmt = select(func.count(EvaluationRun.id))
        if status_filter is not None:
            count_stmt = count_stmt.where(EvaluationRun.status == status_filter)
        total = int(db.execute(count_stmt).scalar_one())

        if _is_postgresql(db):
            items = _list_evaluation_runs_postgresql(
                db,
                limit=limit,
                offset=offset,
                status_filter=status_filter,
            )
        else:
            stmt = select(EvaluationRun)
            if status_filter is not None:
                stmt = stmt.where(EvaluationRun.status == status_filter)
            stmt = (
                stmt.order_by(EvaluationRun.created_at.desc(), EvaluationRun.id.desc())
                .limit(limit)
                .offset(offset)
            )
            runs = db.execute(stmt).scalars().all()
            items = [
                _build_list_item_from_metrics(
                    run_id=run.id,
                    run_name=run.run_name,
                    status=run.status,
                    created_at=run.created_at,
                    metrics=run.metrics,
                )
                for run in runs
            ]
        return items, total
    except SQLAlchemyError as exc:
        raise EvaluationDatabaseError(f"Failed to list evaluation runs: {exc}") from exc


def _list_evaluation_runs_postgresql(
    db: Session,
    *,
    limit: int,
    offset: int,
    status_filter: str | None,
) -> list[dict[str, Any]]:
    """Query PostgreSQL JSONB selecting only lightweight metadata keys."""
    m_jsonb = cast(EvaluationRun.metrics, JSONB)

    # Extract key names server-side without pulling methods/pipelines/per_question bodies.
    method_keys_expr = case(
        (
            func.jsonb_typeof(m_jsonb.op("->")("methods")) == "object",
            text(
                "(SELECT COALESCE(jsonb_agg(k), '[]'::jsonb) "
                "FROM jsonb_object_keys(evaluation_runs.metrics::jsonb -> 'methods') AS k)"
            ),
        ),
        else_=literal(None),
    )
    pipeline_keys_expr = case(
        (
            func.jsonb_typeof(m_jsonb.op("->")("pipelines")) == "object",
            text(
                "(SELECT COALESCE(jsonb_agg(k), '[]'::jsonb) "
                "FROM jsonb_object_keys(evaluation_runs.metrics::jsonb -> 'pipelines') AS k)"
            ),
        ),
        else_=literal(None),
    )
    has_methods_expr = func.jsonb_typeof(m_jsonb.op("->")("methods")) == "object"
    has_pipelines_expr = func.jsonb_typeof(m_jsonb.op("->")("pipelines")) == "object"
    has_paired_expr = func.jsonb_typeof(m_jsonb.op("->")("paired_comparison")) == "object"
    has_per_question_expr = (
        (
            (func.jsonb_typeof(m_jsonb.op("->")("per_question")) == "array")
            & (func.jsonb_array_length(m_jsonb.op("->")("per_question")) > 0)
        )
        | case(
            (
                has_pipelines_expr,
                text(
                    "EXISTS (SELECT 1 FROM jsonb_each(evaluation_runs.metrics::jsonb -> 'pipelines') AS p(k, v) "
                    "WHERE jsonb_typeof(p.v -> 'per_question') = 'array' "
                    "AND jsonb_array_length(p.v -> 'per_question') > 0)"
                ),
            ),
            else_=literal(False),
        )
        | case(
            (
                has_methods_expr,
                text(
                    "EXISTS (SELECT 1 FROM jsonb_each(evaluation_runs.metrics::jsonb -> 'methods') AS m(k, v) "
                    "WHERE (jsonb_typeof(m.v -> 'per_question') = 'array' "
                    "AND jsonb_array_length(m.v -> 'per_question') > 0) "
                    "OR (jsonb_typeof(m.v -> 'unanswerable_diagnostics' -> 'per_question') = 'array' "
                    "AND jsonb_array_length(m.v -> 'unanswerable_diagnostics' -> 'per_question') > 0))"
                ),
            ),
            else_=literal(False),
        )
    )

    stmt = select(
        EvaluationRun.id,
        EvaluationRun.run_name,
        EvaluationRun.status,
        EvaluationRun.created_at,
        m_jsonb.op("->>")("phase").label("phase"),
        m_jsonb.op("->>")("schema_version").label("schema_version"),
        m_jsonb.op("->>")("evaluated_at").label("evaluated_at"),
        m_jsonb.op("->")("config").label("config"),
        m_jsonb.op("->")("counts").label("counts"),
        m_jsonb.op("->")("corpus").label("corpus"),
        has_methods_expr.label("has_methods"),
        has_pipelines_expr.label("has_pipelines"),
        has_paired_expr.label("has_paired"),
        has_per_question_expr.label("has_per_question"),
        method_keys_expr.label("method_keys"),
        pipeline_keys_expr.label("pipeline_keys"),
    )
    if status_filter is not None:
        stmt = stmt.where(EvaluationRun.status == status_filter)
    stmt = (
        stmt.order_by(EvaluationRun.created_at.desc(), EvaluationRun.id.desc())
        .limit(limit)
        .offset(offset)
    )
    rows = db.execute(stmt).mappings().all()
    items: list[dict[str, Any]] = []
    for row in rows:
        config = row["config"] if isinstance(row["config"], Mapping) else {}
        phase = row["phase"] if isinstance(row["phase"], str) else None

        if row["has_pipelines"]:
            run_format = "phase7"
        elif row["has_methods"]:
            run_format = "phase6"
        elif isinstance(phase, str) and "phase7" in phase.lower():
            run_format = "phase7"
        elif row["has_paired"] or row["has_per_question"]:
            run_format = "phase7"
        elif "methods" in config:
            run_format = "phase6"
        else:
            run_format = "unknown"

        method_names = (
            [str(k) for k in row["method_keys"]]
            if isinstance(row["method_keys"], list)
            else (
                [str(m) for m in config["methods"]]
                if isinstance(config.get("methods"), list)
                else []
            )
        )
        pipeline_names = (
            [str(k) for k in row["pipeline_keys"]]
            if isinstance(row["pipeline_keys"], list)
            else []
        )

        items.append(
            {
                "id": row["id"],
                "run_name": row["run_name"],
                "status": row["status"],
                "run_format": run_format,
                "phase": phase,
                "schema_version": (
                    row["schema_version"]
                    if isinstance(row["schema_version"], str)
                    else None
                ),
                "evaluated_at": (
                    row["evaluated_at"]
                    if isinstance(row["evaluated_at"], str)
                    else None
                ),
                "created_at": row["created_at"],
                "config": dict(config),
                "methods": method_names,
                "pipelines": pipeline_names,
                "counts": dict(row["counts"]) if isinstance(row["counts"], Mapping) else None,
                "corpus": dict(row["corpus"]) if isinstance(row["corpus"], Mapping) else None,
                "has_paired_comparison": bool(row["has_paired"]),
                "has_per_question": bool(row["has_per_question"]),
            }
        )
    return items


def get_evaluation_run(db: Session, *, run_id: uuid.UUID) -> EvaluationRun:
    """Return full EvaluationRun ORM object or raise EvaluationNotFoundError."""
    try:
        run = db.get(EvaluationRun, run_id)
    except SQLAlchemyError as exc:
        raise EvaluationDatabaseError(
            f"Failed to retrieve evaluation run '{run_id}': {exc}"
        ) from exc
    if run is None:
        raise EvaluationNotFoundError(f"Evaluation run '{run_id}' not found.")
    return run


def get_evaluation_summary(db: Session, *, run_id: uuid.UUID) -> dict[str, Any]:
    """Return frontend-friendly summary without transferring per-question payloads."""
    try:
        if _is_postgresql(db):
            return _get_evaluation_summary_postgresql(db, run_id=run_id)

        run = get_evaluation_run(db, run_id=run_id)
        return build_evaluation_summary_payload(
            run_id=run.id,
            run_name=run.run_name,
            status=run.status,
            created_at=run.created_at,
            metrics=run.metrics,
        )
    except EvaluationNotFoundError:
        raise
    except SQLAlchemyError as exc:
        raise EvaluationDatabaseError(
            f"Failed to retrieve summary for evaluation run '{run_id}': {exc}"
        ) from exc


def _get_evaluation_summary_postgresql(
    db: Session,
    *,
    run_id: uuid.UUID,
) -> dict[str, Any]:
    m_jsonb = cast(EvaluationRun.metrics, JSONB)

    stripped_methods_expr = case(
        (
            func.jsonb_typeof(m_jsonb.op("->")("methods")) == "object",
            text(
                "(SELECT jsonb_object_agg("
                "k, "
                "(v - 'per_question') || "
                "CASE WHEN jsonb_typeof(v -> 'unanswerable_diagnostics') = 'object' "
                "THEN jsonb_build_object('unanswerable_diagnostics', (v -> 'unanswerable_diagnostics') - 'per_question') "
                "ELSE '{}'::jsonb END"
                ") FROM jsonb_each(evaluation_runs.metrics::jsonb -> 'methods') AS t(k, v))"
            ),
        ),
        else_=literal(None),
    )
    stripped_pipelines_expr = case(
        (
            func.jsonb_typeof(m_jsonb.op("->")("pipelines")) == "object",
            text(
                "(SELECT jsonb_object_agg(k, v - 'per_question') "
                "FROM jsonb_each(evaluation_runs.metrics::jsonb -> 'pipelines') AS t(k, v))"
            ),
        ),
        else_=literal(None),
    )

    stmt = select(
        EvaluationRun.id,
        EvaluationRun.run_name,
        EvaluationRun.status,
        EvaluationRun.created_at,
        m_jsonb.op("-")("per_question")
        .op("-")("methods")
        .op("-")("pipelines")
        .label("base_metrics"),
        stripped_methods_expr.label("stripped_methods"),
        stripped_pipelines_expr.label("stripped_pipelines"),
    ).where(EvaluationRun.id == run_id)

    row = db.execute(stmt).mappings().first()
    if row is None:
        raise EvaluationNotFoundError(f"Evaluation run '{run_id}' not found.")

    reconstructed: dict[str, Any] = (
        dict(row["base_metrics"]) if isinstance(row["base_metrics"], Mapping) else {}
    )
    if isinstance(row["stripped_methods"], Mapping):
        reconstructed["methods"] = row["stripped_methods"]
    if isinstance(row["stripped_pipelines"], Mapping):
        reconstructed["pipelines"] = row["stripped_pipelines"]

    return build_evaluation_summary_payload(
        run_id=row["id"],
        run_name=row["run_name"],
        status=row["status"],
        created_at=row["created_at"],
        metrics=reconstructed,
    )


def _group_phase7_pipeline_questions(
    pipelines: Mapping[str, Any],
    *,
    pipeline_filter: str | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    has_any_per_question = False
    ordered_qids: list[str] = []
    grouped: dict[str, dict[str, Any]] = {}

    for pipe_name, pipe_entry in pipelines.items():
        if not isinstance(pipe_entry, Mapping):
            continue
        pq_list = pipe_entry.get("per_question")
        if not isinstance(pq_list, list):
            continue
        if len(pq_list) > 0:
            has_any_per_question = True
        if pipeline_filter is not None and str(pipe_name) != pipeline_filter:
            continue

        for idx, record in enumerate(pq_list):
            if not isinstance(record, Mapping):
                continue
            raw_qid = record.get("question_id")
            qid = str(raw_qid) if raw_qid is not None else f"_idx_{idx}"
            if qid not in grouped:
                ordered_qids.append(qid)
                grouped[qid] = {
                    "question_id": str(raw_qid) if raw_qid is not None else None,
                    "question_type": record.get("question_type"),
                    "is_answerable": record.get("is_answerable"),
                    "expected_doc_id": record.get("expected_doc_id"),
                    "expected_page": record.get("expected_page"),
                    "pipelines": {},
                }
            else:
                item = grouped[qid]
                for meta_key in (
                    "question_type",
                    "is_answerable",
                    "expected_doc_id",
                    "expected_page",
                ):
                    if item.get(meta_key) is None and record.get(meta_key) is not None:
                        item[meta_key] = record.get(meta_key)

            grouped[qid]["pipelines"][str(pipe_name)] = dict(record)

    return has_any_per_question, [grouped[qid] for qid in ordered_qids]


def _group_phase6_method_questions(
    methods: Mapping[str, Any],
    *,
    method_filter: str | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    has_any_per_question = False
    ordered_qids: list[str] = []
    grouped: dict[str, dict[str, Any]] = {}

    for method_name, method_entry in methods.items():
        if not isinstance(method_entry, Mapping):
            continue

        ans_list = method_entry.get("per_question")
        unans_block = method_entry.get("unanswerable_diagnostics")
        unans_list = (
            unans_block.get("per_question")
            if isinstance(unans_block, Mapping)
            else None
        )

        if isinstance(ans_list, list) and len(ans_list) > 0:
            has_any_per_question = True
        if isinstance(unans_list, list) and len(unans_list) > 0:
            has_any_per_question = True

        if method_filter is not None and str(method_name) != method_filter:
            continue

        for default_answerable, pq_list in ((True, ans_list), (False, unans_list)):
            if not isinstance(pq_list, list):
                continue
            for idx, record in enumerate(pq_list):
                if not isinstance(record, Mapping):
                    continue
                raw_qid = record.get("question_id")
                qid = str(raw_qid) if raw_qid is not None else f"_{default_answerable}_{idx}"
                if qid not in grouped:
                    ordered_qids.append(qid)
                    is_ans = (
                        record["is_answerable"]
                        if isinstance(record.get("is_answerable"), bool)
                        else default_answerable
                    )
                    grouped[qid] = {
                        "question_id": str(raw_qid) if raw_qid is not None else None,
                        "question_type": record.get("question_type"),
                        "is_answerable": is_ans,
                        "expected_doc_id": record.get("expected_doc_id"),
                        "expected_page": record.get("expected_page"),
                        "methods": {},
                    }
                grouped[qid]["methods"][str(method_name)] = dict(record)

    return has_any_per_question, [grouped[qid] for qid in ordered_qids]


def get_evaluation_questions(
    db: Session,
    *,
    run_id: uuid.UUID,
    limit: int = 20,
    offset: int = 0,
    pipeline_filter: str | None = None,
    method_filter: str | None = None,
    is_answerable: bool | None = None,
) -> dict[str, Any]:
    """Return paginated per-question results when available, without fabricating missing data."""
    run = get_evaluation_run(db, run_id=run_id)
    metrics = run.metrics if isinstance(run.metrics, Mapping) else {}
    run_format = detect_run_format(metrics)

    items: list[dict[str, Any]] = []
    available = False
    message: str | None = None

    top_pq = metrics.get("per_question")
    pipelines = metrics.get("pipelines")
    methods = metrics.get("methods")

    if isinstance(top_pq, list) and len(top_pq) > 0:
        available = True
        for entry in top_pq:
            if not isinstance(entry, Mapping):
                continue
            item = dict(entry)
            if pipeline_filter is not None:
                if isinstance(item.get("pipelines"), Mapping):
                    if pipeline_filter not in item["pipelines"]:
                        continue
                    item["pipelines"] = {
                        pipeline_filter: item["pipelines"][pipeline_filter]
                    }
                elif item.get("pipeline") != pipeline_filter:
                    continue
            if method_filter is not None:
                if isinstance(item.get("methods"), Mapping):
                    if method_filter not in item["methods"]:
                        continue
                    item["methods"] = {
                        method_filter: item["methods"][method_filter]
                    }
                elif item.get("method") != method_filter:
                    continue
            items.append(item)
    elif isinstance(pipelines, Mapping):
        available, items = _group_phase7_pipeline_questions(
            pipelines,
            pipeline_filter=pipeline_filter,
        )
    elif isinstance(methods, Mapping):
        available, items = _group_phase6_method_questions(
            methods,
            method_filter=method_filter,
        )

    if not available:
        message = (
            UNAVAILABLE_QUESTIONS_MESSAGE_PHASE6
            if run_format == "phase6"
            else UNAVAILABLE_QUESTIONS_MESSAGE_GENERIC
        )
        return {
            "run_id": run.id,
            "run_name": run.run_name,
            "status": run.status,
            "run_format": run_format,
            "available": False,
            "message": message,
            "items": [],
            "total": 0,
            "limit": limit,
            "offset": offset,
        }

    if is_answerable is not None:
        items = [item for item in items if item.get("is_answerable") is is_answerable]

    total = len(items)
    page_items = items[offset : offset + limit]
    return {
        "run_id": run.id,
        "run_name": run.run_name,
        "status": run.status,
        "run_format": run_format,
        "available": True,
        "message": None,
        "items": page_items,
        "total": total,
        "limit": limit,
        "offset": offset,
    }
