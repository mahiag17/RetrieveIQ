"""Pure Python retrieval evaluation metrics and latency/score aggregation utilities."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate that a metric cutoff parameter is a strictly positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _normalize_relevant_set(relevant_chunk_ids: Iterable[str]) -> set[str]:
    """Validate and normalize a non-empty relevant chunk ID collection."""
    relevant: set[str] = set()
    for cid in relevant_chunk_ids:
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"Relevant chunk_id must be a non-empty string, got {cid!r}.")
        relevant.add(cid.strip())

    if not relevant:
        raise ValueError(
            "relevant_chunk_ids must be non-empty; unanswerable queries must be evaluated separately."
        )
    return relevant


def deduplicate_chunk_ids(retrieved_chunk_ids: Sequence[str]) -> list[str]:
    """Preserve rank order while removing empty or duplicate retrieved chunk IDs."""
    if isinstance(retrieved_chunk_ids, (str, bytes, bytearray)):
        raise TypeError("retrieved_chunk_ids must be a sequence of chunk_id strings.")

    seen: set[str] = set()
    ordered: list[str] = []
    for cid in retrieved_chunk_ids:
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"Retrieved chunk_id must be a non-empty string, got {cid!r}.")
        normalized = cid.strip()
        if normalized not in seen:
            seen.add(normalized)
            ordered.append(normalized)
    return ordered


def recall_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Iterable[str],
    k: int,
) -> float:
    """Compute Recall@K = |R_q intersection C_{q,K}| / |R_q| for one answerable query."""
    cutoff = _validate_positive_int(k, "k")
    relevant = _normalize_relevant_set(relevant_chunk_ids)
    top_k = set(deduplicate_chunk_ids(retrieved_chunk_ids)[:cutoff])
    return len(relevant & top_k) / len(relevant)


def hit_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Iterable[str],
    k: int,
) -> float:
    """Compute Hit@K (1.0 if at least one relevant chunk appears in top K, else 0.0)."""
    cutoff = _validate_positive_int(k, "k")
    relevant = _normalize_relevant_set(relevant_chunk_ids)
    top_k = set(deduplicate_chunk_ids(retrieved_chunk_ids)[:cutoff])
    return 1.0 if (relevant & top_k) else 0.0


def reciprocal_rank(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Iterable[str],
    *,
    cutoff: int | None = None,
) -> float:
    """Compute Reciprocal Rank (1 / rank of first relevant chunk, or 0.0 on miss)."""
    resolved_cutoff = (
        _validate_positive_int(cutoff, "cutoff") if cutoff is not None else None
    )
    relevant = _normalize_relevant_set(relevant_chunk_ids)
    ranked = deduplicate_chunk_ids(retrieved_chunk_ids)
    if resolved_cutoff is not None:
        ranked = ranked[:resolved_cutoff]

    for idx, cid in enumerate(ranked, start=1):
        if cid in relevant:
            return 1.0 / idx
    return 0.0


def mean_recall_at_k(
    query_results: Sequence[tuple[Sequence[str], Iterable[str]]],
    k: int,
) -> float:
    """Compute mean Recall@K across a non-empty sequence of answerable queries."""
    if not query_results:
        raise ValueError("query_results must be non-empty.")
    cutoff = _validate_positive_int(k, "k")
    total = sum(recall_at_k(retrieved, relevant, cutoff) for retrieved, relevant in query_results)
    return total / len(query_results)


def mean_hit_at_k(
    query_results: Sequence[tuple[Sequence[str], Iterable[str]]],
    k: int,
) -> float:
    """Compute mean Hit@K across a non-empty sequence of answerable queries."""
    if not query_results:
        raise ValueError("query_results must be non-empty.")
    cutoff = _validate_positive_int(k, "k")
    total = sum(hit_at_k(retrieved, relevant, cutoff) for retrieved, relevant in query_results)
    return total / len(query_results)


def mean_reciprocal_rank(
    query_results: Sequence[tuple[Sequence[str], Iterable[str]]],
    *,
    cutoff: int | None = None,
) -> float:
    """Compute Mean Reciprocal Rank (MRR) across a non-empty sequence of queries."""
    if not query_results:
        raise ValueError("query_results must be non-empty.")
    resolved_cutoff = (
        _validate_positive_int(cutoff, "cutoff") if cutoff is not None else None
    )
    total = sum(
        reciprocal_rank(retrieved, relevant, cutoff=resolved_cutoff)
        for retrieved, relevant in query_results
    )
    return total / len(query_results)


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) from a sorted non-empty list."""
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (pct / 100.0) * (len(sorted_values) - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = pos - lower
    return float(
        sorted_values[lower] + fraction * (sorted_values[upper] - sorted_values[lower])
    )


def summarize_latencies(latencies_ms: Sequence[float]) -> dict[str, float | int]:
    """Compute count, min, mean, p50, p95, and max for non-negative millisecond timings."""
    if not latencies_ms:
        raise ValueError("latencies_ms must be non-empty.")

    cleaned: list[float] = []
    for value in latencies_ms:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Latency value must be numeric, got {value!r}.")
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"Latency value must be finite and >= 0, got {value!r}.")
        cleaned.append(fval)

    cleaned.sort()
    return {
        "count": len(cleaned),
        "min_ms": cleaned[0],
        "mean_ms": sum(cleaned) / len(cleaned),
        "p50_ms": _percentile(cleaned, 50.0),
        "p95_ms": _percentile(cleaned, 95.0),
        "max_ms": cleaned[-1],
    }


def summarize_scores(scores: Sequence[float]) -> dict[str, float | int | None]:
    """Compute summary statistics (count, min, mean, p50, p95, max) for numeric scores."""
    if not scores:
        return {
            "count": 0,
            "min": None,
            "mean": None,
            "p50": None,
            "p95": None,
            "max": None,
        }

    cleaned: list[float] = []
    for value in scores:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Score value must be numeric, got {value!r}.")
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Score value must be finite, got {value!r}.")
        cleaned.append(fval)

    cleaned.sort()
    return {
        "count": len(cleaned),
        "min": cleaned[0],
        "mean": sum(cleaned) / len(cleaned),
        "p50": _percentile(cleaned, 50.0),
        "p95": _percentile(cleaned, 95.0),
        "max": cleaned[-1],
    }


def compute_threshold_diagnostics(
    answerable_top1_scores: Sequence[float],
    unanswerable_top1_scores: Sequence[float],
    thresholds: Sequence[float],
) -> list[dict[str, float | int]]:
    """Evaluate answerable retention vs. unanswerable rejection across score cutoffs."""
    ans_count = len(answerable_top1_scores)
    unans_count = len(unanswerable_top1_scores)
    diagnostics: list[dict[str, float | int]] = []

    for threshold in thresholds:
        t = float(threshold)
        unans_rejected = sum(1 for score in unanswerable_top1_scores if float(score) < t)
        ans_retained = sum(1 for score in answerable_top1_scores if float(score) >= t)
        diagnostics.append(
            {
                "threshold": t,
                "unanswerable_rejected": unans_rejected,
                "unanswerable_total": unans_count,
                "unanswerable_rejection_rate": (
                    unans_rejected / unans_count if unans_count else 0.0
                ),
                "answerable_retained": ans_retained,
                "answerable_total": ans_count,
                "answerable_retention_rate": (
                    ans_retained / ans_count if ans_count else 0.0
                ),
            }
        )
    return diagnostics


def evaluate_query_predictions(
    records: Sequence[Mapping[str, Any]],
    *,
    k_values: Sequence[int] = (5, 10),
    mrr_cutoff: int = 10,
) -> dict[str, Any]:
    """Compute aggregate and per-question-type metrics over answerable query predictions."""
    if not records:
        raise ValueError("records must be non-empty.")

    resolved_ks = [_validate_positive_int(k, "k_values element") for k in k_values]
    resolved_mrr_cutoff = _validate_positive_int(mrr_cutoff, "mrr_cutoff")

    pairs: list[tuple[Sequence[str], Iterable[str]]] = []
    grouped: dict[str, list[tuple[Sequence[str], Iterable[str]]]] = defaultdict(list)

    for idx, rec in enumerate(records):
        retrieved = rec.get("retrieved_chunk_ids")
        relevant = rec.get("relevant_chunk_ids")
        if retrieved is None or relevant is None:
            raise ValueError(
                f"records[{idx}] must define 'retrieved_chunk_ids' and 'relevant_chunk_ids'."
            )
        pair = (retrieved, relevant)
        pairs.append(pair)
        q_type = rec.get("question_type")
        if isinstance(q_type, str) and q_type.strip():
            grouped[q_type.strip()].append(pair)

    summary: dict[str, Any] = {
        "count": len(pairs),
        f"mrr_at_{resolved_mrr_cutoff}": mean_reciprocal_rank(
            pairs, cutoff=resolved_mrr_cutoff
        ),
    }
    for k in resolved_ks:
        summary[f"recall_at_{k}"] = mean_recall_at_k(pairs, k)
        summary[f"hit_at_{k}"] = mean_hit_at_k(pairs, k)

    by_type: dict[str, dict[str, float | int]] = {}
    for q_type, group_pairs in sorted(grouped.items()):
        entry: dict[str, float | int] = {
            "count": len(group_pairs),
            f"mrr_at_{resolved_mrr_cutoff}": mean_reciprocal_rank(
                group_pairs, cutoff=resolved_mrr_cutoff
            ),
        }
        for k in resolved_ks:
            entry[f"recall_at_{k}"] = mean_recall_at_k(group_pairs, k)
            entry[f"hit_at_{k}"] = mean_hit_at_k(group_pairs, k)
        by_type[q_type] = entry

    summary["by_question_type"] = by_type
    return summary
