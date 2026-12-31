"""Retrieval benchmark evaluation runner built over RetrievalDispatcher."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentChunk, EvaluationRun
from app.evaluation.metrics import (
    evaluate_query_predictions,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_latencies,
    summarize_scores,
)
from app.evaluation.qrels import (
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_QRELS_PATH,
    QrelsError,
    compute_sha256_bytes,
    load_qrels,
    validate_qrels,
)
from app.retrieval.dispatcher import (
    RetrievalDispatcher,
    RetrievalDispatcherError,
    RetrievalMethod,
)
from app.retrieval.hybrid import DEFAULT_CANDIDATE_K

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REPORT_PATH = REPO_ROOT / "docs" / "evaluation_report.md"

DEFAULT_METHODS: tuple[RetrievalMethod, ...] = (
    RetrievalMethod.BM25,
    RetrievalMethod.DENSE,
    RetrievalMethod.HYBRID,
    RetrievalMethod.HYBRID_RERANK,
)
DEFAULT_EVAL_TOP_K = 10
DEFAULT_REPETITIONS = 3
DEFAULT_WARMUP_QUERY = (
    "How does dense passage retrieval represent questions and passages?"
)


class EvaluationRunnerError(RuntimeError):
    """Raised when benchmark loading, retrieval execution, or persistence fails."""


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


def normalize_methods(
    methods: Sequence[RetrievalMethod | str] | None,
) -> list[RetrievalMethod]:
    """Validate and deduplicate retrieval methods while preserving order."""
    raw = DEFAULT_METHODS if methods is None else methods
    if not raw:
        raise ValueError("At least one retrieval method must be specified.")

    resolved: list[RetrievalMethod] = []
    seen: set[RetrievalMethod] = set()
    for item in raw:
        if isinstance(item, RetrievalMethod):
            method = item
        elif isinstance(item, str) and item.strip():
            try:
                method = RetrievalMethod(item.strip().lower())
            except ValueError as exc:
                raise ValueError(
                    f"Unsupported retrieval method {item!r}. "
                    f"Expected one of: {', '.join(m.value for m in RetrievalMethod)}."
                ) from exc
        else:
            raise ValueError(f"Unsupported retrieval method: {item!r}.")

        if method not in seen:
            seen.add(method)
            resolved.append(method)
    return resolved


def _inspect_component_state(dispatcher: Any) -> dict[str, bool | None]:
    """Inspect whether retriever indexes/models are already initialized without loading them."""
    bm25 = getattr(dispatcher, "bm25_retriever", None)
    dense = getattr(dispatcher, "dense_retriever", None)
    embedder = getattr(dense, "embedder", None)
    reranker = getattr(dispatcher, "reranker", None)

    bm25_built = getattr(bm25, "is_built", None)
    bge_loaded = getattr(embedder, "is_loaded", None)
    ce_loaded = getattr(reranker, "is_loaded", None)

    return {
        "bm25_index_built": bm25_built if isinstance(bm25_built, bool) else None,
        "bge_model_loaded": bge_loaded if isinstance(bge_loaded, bool) else None,
        "cross_encoder_loaded": ce_loaded if isinstance(ce_loaded, bool) else None,
    }


def _classify_warmup(
    method: RetrievalMethod,
    state_before: dict[str, bool | None],
) -> tuple[bool | None, str]:
    """Determine whether warm-up included cold initialization or reused loaded state."""
    if method is RetrievalMethod.BM25:
        built = state_before.get("bm25_index_built")
        if built is False:
            return True, "cold_bm25_index_build"
        if built is True:
            return False, "already_built_bm25_index"
        return None, "unknown_state"

    if method is RetrievalMethod.DENSE:
        loaded = state_before.get("bge_model_loaded")
        if loaded is False:
            return True, "cold_bge_model_load"
        if loaded is True:
            return False, "already_loaded_bge_model"
        return None, "unknown_state"

    if method is RetrievalMethod.HYBRID:
        bge = state_before.get("bge_model_loaded")
        bm25 = state_before.get("bm25_index_built")
        if bge is False or bm25 is False:
            return True, "partial_or_full_cold_start"
        if bge is True and bm25 is True:
            return False, "already_loaded_components"
        return None, "unknown_state"

    # HYBRID_RERANK
    ce = state_before.get("cross_encoder_loaded")
    bge = state_before.get("bge_model_loaded")
    bm25 = state_before.get("bm25_index_built")
    if ce is False and bge is False:
        return True, "cold_bge_and_cross_encoder_load"
    if ce is False:
        return True, "cold_cross_encoder_load_only"
    if ce is True and bge is True and (bm25 is True or bm25 is None):
        return False, "already_loaded_components"
    return None, "unknown_state"


def _validate_benchmark_alignment(
    benchmark: dict[str, Any],
    qrels_data: dict[str, Any],
    qrels_map: dict[str, list[str]],
    *,
    benchmark_sha256: str,
    require_reviewed: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Ensure benchmark.json and benchmark_qrels.json match identically."""
    if require_reviewed and qrels_data.get("reviewed") is not True:
        raise EvaluationRunnerError(
            "benchmark_qrels.json has reviewed!=True; complete manual review before evaluation."
        )

    qrels_b_sha = qrels_data.get("benchmark_sha256")
    if isinstance(qrels_b_sha, str) and qrels_b_sha != benchmark_sha256:
        raise EvaluationRunnerError(
            "benchmark_qrels.json benchmark_sha256 does not match benchmark.json."
        )

    answerable: list[dict[str, Any]] = []
    unanswerable: list[dict[str, Any]] = []
    for question in benchmark.get("questions", []):
        if question.get("is_answerable") is True:
            qid = question["question_id"]
            if qid not in qrels_map or not qrels_map[qid]:
                raise EvaluationRunnerError(
                    f"Answerable question '{qid}' missing relevant_chunk_ids in qrels."
                )
            answerable.append(question)
        elif question.get("is_answerable") is False:
            if question.get("question_id") in qrels_map:
                raise EvaluationRunnerError(
                    f"Unanswerable question '{question.get('question_id')}' must not appear in qrels."
                )
            unanswerable.append(question)

    if not answerable:
        raise EvaluationRunnerError("Benchmark contains no answerable questions.")
    return answerable, unanswerable


def _strip_passage_text(passages: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Extract only chunk IDs, doc IDs, pages, ranks, and scores (no text)."""
    chunk_ids: list[str] = []
    doc_ids: list[str] = []
    pages: list[int] = []
    scores: list[float] = []
    for item in passages:
        chunk_ids.append(str(item["chunk_id"]))
        doc_ids.append(str(item["doc_id"]))
        pages.append(int(item["page"]))
        scores.append(float(item["score"]))
    return {
        "retrieved_chunk_ids": chunk_ids,
        "retrieved_doc_ids": doc_ids,
        "retrieved_pages": pages,
        "retrieved_scores": scores,
    }


def render_markdown_report(result: dict[str, Any]) -> str:
    """Render an evaluation result payload as a clean Markdown comparison report."""
    config = result["config"]
    corpus = result["corpus"]
    counts = result["counts"]
    methods_data: dict[str, Any] = result["methods"]

    top_k = config["top_k"]
    eval_k_values = config["k_values"]
    mrr_cutoff = config["mrr_cutoff"]

    lines = [
        "# RetrieveIQ — Phase 6 Retrieval Evaluation Report",
        "",
        "> **Scope Note:** These results evaluate retrieval on RetrieveIQ's internal **9-paper, "
        f"{corpus['chunks']:,}-chunk benchmark** (`{counts['answerable']}` answerable questions across "
        f"`{counts['relevant_chunk_ids']}` audited chunk judgments and `{counts['unanswerable']}` "
        "unanswerable questions). They measure RetrieveIQ's corpus performance and are **not** a "
        "general-purpose open-domain retrieval benchmark.",
        "",
        "## 1. Run Metadata & Configuration",
        "",
        f"- **Run Name:** `{result['run_name']}`",
        f"- **Evaluation Run ID:** `{result.get('evaluation_run_id') or 'dry-run (not persisted)'}`",
        f"- **Timestamp (UTC):** `{result['evaluated_at']}`",
        f"- **Benchmark Version / SHA-256:** `{result['benchmark_version']}` / `{result['benchmark_sha256'][:12]}...`",
        f"- **Qrels SHA-256 / Status:** `{result['qrels_sha256'][:12]}...` (`reviewed={result['qrels_reviewed']}`)",
        f"- **Corpus State:** `{corpus['documents']}` documents, `{corpus['chunks']}` chunks",
        f"- **Retrieval Settings:** `top_k={top_k}`, `candidate_k={config['candidate_k']}`, "
        f"`doc_id=None` (full-corpus search), `repetitions={config['repetitions']}`, "
        f"`warmup_runs={config['warmup_runs']}`, Gemini calls=`0`",
        "",
        "## 2. Retrieval Accuracy & Steady-State Latency Comparison",
        "",
    ]

    include_20 = 20 in eval_k_values
    if include_20:
        lines.extend(
            [
                "| Method | Recall@5 | Recall@10 | Recall@20 | Hit@5 | Hit@10 | MRR@10 | Avg (ms) | P50 (ms) | P95 (ms) | Warm-Up (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
    else:
        lines.extend(
            [
                "| Method | Recall@5 | Recall@10 | Hit@5 | Hit@10 | MRR@10 | Avg (ms) | P50 (ms) | P95 (ms) | Warm-Up (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )

    for method_name, entry in methods_data.items():
        metrics = entry["metrics"]
        lat = entry["latency"]["all_queries_ms"]
        warmup = entry["warmup"]
        warmup_str = (
            f"{warmup['first_warmup_ms']:.1f} ({warmup['classification']})"
            if warmup.get("first_warmup_ms") is not None
            else "—"
        )
        def _fmt_metric(mapping: dict[str, Any], key: str) -> str:
            val = mapping.get(key)
            return f"{val:.4f}" if isinstance(val, (int, float)) else "—"

        base_cols = [
            f"`{method_name}`",
            _fmt_metric(metrics, "recall_at_5"),
            _fmt_metric(metrics, "recall_at_10"),
        ]
        if include_20:
            base_cols.append(_fmt_metric(metrics, "recall_at_20"))
        base_cols.extend(
            [
                _fmt_metric(metrics, "hit_at_5"),
                _fmt_metric(metrics, "hit_at_10"),
                _fmt_metric(metrics, f"mrr_at_{mrr_cutoff}"),
                f"{lat['mean_ms']:.2f}",
                f"{lat['p50_ms']:.2f}",
                f"{lat['p95_ms']:.2f}",
                warmup_str,
            ]
        )
        lines.append("| " + " | ".join(base_cols) + " |")

    lines.extend(
        [
            "",
            "## 3. Breakdown by Question Type",
            "",
            "| Method | Question Type | Count | Recall@5 | Recall@10 | Hit@5 | Hit@10 | MRR@10 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for method_name, entry in methods_data.items():
        by_type = entry["metrics"].get("by_question_type", {})
        for q_type, t_metrics in by_type.items():
            r5 = f"{t_metrics['recall_at_5']:.4f}" if "recall_at_5" in t_metrics else "—"
            r10 = f"{t_metrics['recall_at_10']:.4f}" if "recall_at_10" in t_metrics else "—"
            h5 = f"{t_metrics['hit_at_5']:.4f}" if "hit_at_5" in t_metrics else "—"
            h10 = f"{t_metrics['hit_at_10']:.4f}" if "hit_at_10" in t_metrics else "—"
            mrr = f"{t_metrics[f'mrr_at_{mrr_cutoff}']:.4f}" if f"mrr_at_{mrr_cutoff}" in t_metrics else "—"
            lines.append(
                f"| `{method_name}` | `{q_type}` | {t_metrics['count']} | "
                f"{r5} | {r10} | {h5} | {h10} | {mrr} |"
            )

    lines.extend(
        [
            "",
            "## 4. Unanswerable Question Score Separation (No Gemini)",
            "",
            f"Evaluated separately across the `{counts['unanswerable']}` unanswerable questions "
            "(excluded from Recall@K and MRR@10).",
            "",
            "| Method | Answerable Top-1 (min / mean / max) | Unanswerable Top-1 (min / mean / max) | Unanswerable Avg (ms) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for method_name, entry in methods_data.items():
        unans = entry["unanswerable_diagnostics"]
        a_stats = unans["answerable_top1_score_stats"]
        u_stats = unans["top1_score_stats"]
        u_lat = unans["latency"]["mean_ms"]
        a_fmt = (
            f"{a_stats['min']:.4f} / {a_stats['mean']:.4f} / {a_stats['max']:.4f}"
            if a_stats["count"]
            else "—"
        )
        u_fmt = (
            f"{u_stats['min']:.4f} / {u_stats['mean']:.4f} / {u_stats['max']:.4f}"
            if u_stats["count"]
            else "—"
        )
        lines.append(f"| `{method_name}` | {a_fmt} | {u_fmt} | {u_lat:.2f} |")

    lines.extend(
        [
            "",
            "## 5. Measurement Methodology & Known Limitations",
            "",
            "- **Warm-up isolation:** Each method executes warm-up query calls before steady-state timing begins so DB connections and lazily loaded models (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`) do not inflate steady-state latency.",
            "- **Component reuse attribution:** When sequential methods share already-loaded models (e.g., `hybrid` reusing BGE loaded by `dense`), the report classifies warm-up as `already_loaded_*` rather than falsely claiming cold-start load timing.",
            "- **Single-page qrels ceiling:** Ground-truth chunks are audited against the single cited page in `benchmark.json`; valid passages paraphrased on uncited pages are not marked relevant.",
            "- **Corpus scale:** BM25 runs in memory over 2,008 chunks on CPU alongside BGE/Cross-Encoder CPU inference; latency numbers reflect local CPU execution.",
        ]
    )
    return "\n".join(lines) + "\n"


def save_markdown_report(
    result: dict[str, Any],
    output_path: Path = DEFAULT_REPORT_PATH,
) -> Path:
    """Write rendered Markdown report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_markdown_report(result), encoding="utf-8")
    return output_path


class EvaluationRunner:
    """Runs reproducible offline/live retrieval evaluations across all four methods."""

    def __init__(
        self,
        dispatcher: RetrievalDispatcher | Any | None = None,
        *,
        benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
        qrels_path: Path = DEFAULT_QRELS_PATH,
        require_reviewed_qrels: bool = True,
        timer: Callable[[], float] | None = None,
    ) -> None:
        self.dispatcher = (
            dispatcher if dispatcher is not None else RetrievalDispatcher()
        )
        self.benchmark_path = Path(benchmark_path)
        self.qrels_path = Path(qrels_path)
        self.require_reviewed_qrels = require_reviewed_qrels
        self._timer = timer or time.perf_counter

    def _measure_call(
        self,
        *,
        method: RetrievalMethod,
        question: str,
        db_session: Session,
        top_k: int,
        candidate_k: int,
    ) -> tuple[list[dict[str, Any]], float]:
        t0 = self._timer()
        passages = self.dispatcher.retrieve_unrestricted_for_benchmark(
            method=method.value,
            question=question,
            db_session=db_session,
            top_k=top_k,
            candidate_k=candidate_k,
            doc_id=None,  # Strict full-corpus evaluation: never leak gold doc_id.
            trusted_benchmark=True,
        )
        elapsed_ms = max(0.0, (self._timer() - t0) * 1000.0)
        return list(passages), elapsed_ms

    def _evaluate_method(
        self,
        *,
        method: RetrievalMethod,
        db_session: Session,
        answerable_questions: list[dict[str, Any]],
        unanswerable_questions: list[dict[str, Any]],
        qrels_map: dict[str, list[str]],
        top_k: int,
        candidate_k: int,
        k_values: tuple[int, ...],
        mrr_cutoff: int,
        repetitions: int,
        warmup_runs: int,
        warmup_query: str,
    ) -> dict[str, Any]:
        # Separate warm-up / cold-start from steady-state measurements.
        state_before = _inspect_component_state(self.dispatcher)
        included_cold, classification = _classify_warmup(method, state_before)

        warmup_latencies_ms: list[float] = []
        for _ in range(warmup_runs):
            _, w_ms = self._measure_call(
                method=method,
                question=warmup_query,
                db_session=db_session,
                top_k=top_k,
                candidate_k=candidate_k,
            )
            warmup_latencies_ms.append(w_ms)

        state_after_warmup = _inspect_component_state(self.dispatcher)

        # Steady-state measured repetitions across all questions.
        ans_latencies_by_qid: dict[str, list[float]] = {
            q["question_id"]: [] for q in answerable_questions
        }
        unans_latencies_by_qid: dict[str, list[float]] = {
            q["question_id"]: [] for q in unanswerable_questions
        }
        ans_first_pass: dict[str, list[dict[str, Any]]] = {}
        unans_first_pass: dict[str, list[dict[str, Any]]] = {}

        for rep in range(repetitions):
            for q in answerable_questions:
                qid = q["question_id"]
                passages, elapsed_ms = self._measure_call(
                    method=method,
                    question=q["question"],
                    db_session=db_session,
                    top_k=top_k,
                    candidate_k=candidate_k,
                )
                ans_latencies_by_qid[qid].append(elapsed_ms)
                if rep == 0:
                    ans_first_pass[qid] = passages

            for q in unanswerable_questions:
                qid = q["question_id"]
                passages, elapsed_ms = self._measure_call(
                    method=method,
                    question=q["question"],
                    db_session=db_session,
                    top_k=top_k,
                    candidate_k=candidate_k,
                )
                unans_latencies_by_qid[qid].append(elapsed_ms)
                if rep == 0:
                    unans_first_pass[qid] = passages

        # Compute accuracy & per-question diagnostics on answerable questions.
        metric_records: list[dict[str, Any]] = []
        ans_per_question: list[dict[str, Any]] = []
        ans_top1_scores: list[float] = []
        all_ans_latencies: list[float] = []

        for q in answerable_questions:
            qid = q["question_id"]
            relevant_ids = qrels_map[qid]
            relevant_set = set(relevant_ids)
            passages = ans_first_pass[qid]
            extracted = _strip_passage_text(passages)
            retrieved_ids = extracted["retrieved_chunk_ids"]
            retrieved_scores = extracted["retrieved_scores"]
            q_latencies = ans_latencies_by_qid[qid]
            all_ans_latencies.extend(q_latencies)

            if retrieved_scores:
                ans_top1_scores.append(retrieved_scores[0])

            metric_records.append(
                {
                    "question_id": qid,
                    "question_type": q.get("question_type"),
                    "retrieved_chunk_ids": retrieved_ids,
                    "relevant_chunk_ids": relevant_ids,
                }
            )

            hit_ranks = [
                idx
                for idx, cid in enumerate(retrieved_ids, start=1)
                if cid in relevant_set
            ]
            per_q_entry: dict[str, Any] = {
                "question_id": qid,
                "question_type": q.get("question_type"),
                "expected_doc_id": q["doc_id"],
                "expected_page": int(q["page_number"]),
                "relevant_chunk_ids": relevant_ids,
                "retrieved_count": len(retrieved_ids),
                "retrieved_chunk_ids": retrieved_ids,
                "retrieved_ranks": list(range(1, len(retrieved_ids) + 1)),
                "retrieved_doc_ids": extracted["retrieved_doc_ids"],
                "retrieved_pages": extracted["retrieved_pages"],
                "retrieved_scores": retrieved_scores,
                "top1_score": retrieved_scores[0] if retrieved_scores else None,
                "hit_ranks": hit_ranks,
                "reciprocal_rank": reciprocal_rank(
                    retrieved_ids, relevant_ids, cutoff=mrr_cutoff
                ),
                "mean_latency_ms": sum(q_latencies) / len(q_latencies),
                "latencies_ms": q_latencies,
            }
            for k in k_values:
                per_q_entry[f"recall_at_{k}"] = recall_at_k(
                    retrieved_ids, relevant_ids, k
                )
                per_q_entry[f"hit_at_{k}"] = hit_at_k(retrieved_ids, relevant_ids, k)
            ans_per_question.append(per_q_entry)

        accuracy_summary = evaluate_query_predictions(
            metric_records, k_values=k_values, mrr_cutoff=mrr_cutoff
        )

        # Evaluate unanswerable questions completely separately.
        unans_per_question: list[dict[str, Any]] = []
        unans_top1_scores: list[float] = []
        all_unans_latencies: list[float] = []
        for q in unanswerable_questions:
            qid = q["question_id"]
            passages = unans_first_pass[qid]
            extracted = _strip_passage_text(passages)
            retrieved_scores = extracted["retrieved_scores"]
            q_latencies = unans_latencies_by_qid[qid]
            all_unans_latencies.extend(q_latencies)

            if retrieved_scores:
                unans_top1_scores.append(retrieved_scores[0])

            unans_per_question.append(
                {
                    "question_id": qid,
                    "question_type": q.get("question_type"),
                    "retrieved_count": len(extracted["retrieved_chunk_ids"]),
                    "retrieved_chunk_ids": extracted["retrieved_chunk_ids"],
                    "retrieved_ranks": list(
                        range(1, len(extracted["retrieved_chunk_ids"]) + 1)
                    ),
                    "retrieved_doc_ids": extracted["retrieved_doc_ids"],
                    "retrieved_pages": extracted["retrieved_pages"],
                    "retrieved_scores": retrieved_scores,
                    "top1_score": retrieved_scores[0] if retrieved_scores else None,
                    "mean_latency_ms": sum(q_latencies) / len(q_latencies),
                    "latencies_ms": q_latencies,
                }
            )

        all_steady_latencies = all_ans_latencies + all_unans_latencies
        latency_block: dict[str, Any] = {
            "answerable_ms": summarize_latencies(all_ans_latencies),
            "all_queries_ms": summarize_latencies(all_steady_latencies),
        }
        unans_latency_stats = (
            summarize_latencies(all_unans_latencies)
            if all_unans_latencies
            else {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
        )

        return {
            "method": method.value,
            "warmup": {
                "warmup_runs": warmup_runs,
                "warmup_query": warmup_query,
                "state_before_warmup": state_before,
                "state_after_warmup": state_after_warmup,
                "included_cold_start": included_cold,
                "classification": classification,
                "first_warmup_ms": (
                    warmup_latencies_ms[0] if warmup_latencies_ms else None
                ),
                "warmup_latencies_ms": warmup_latencies_ms,
            },
            "metrics": accuracy_summary,
            "latency": latency_block,
            "per_question": ans_per_question,
            "unanswerable_diagnostics": {
                "question_count": len(unanswerable_questions),
                "top1_score_stats": summarize_scores(unans_top1_scores),
                "answerable_top1_score_stats": summarize_scores(ans_top1_scores),
                "latency": unans_latency_stats,
                "per_question": unans_per_question,
            },
        }

    def run(
        self,
        db_session: Session,
        *,
        run_name: str | None = None,
        methods: Sequence[RetrievalMethod | str] | None = None,
        top_k: int = DEFAULT_EVAL_TOP_K,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        include_recall_20: bool = False,
        repetitions: int = DEFAULT_REPETITIONS,
        warmup_runs: int = 1,
        warmup_query: str = DEFAULT_WARMUP_QUERY,
        persist_to_db: bool = True,
    ) -> dict[str, Any]:
        """Execute end-to-end retrieval evaluation and optionally persist to evaluation_runs."""
        resolved_methods = normalize_methods(methods)
        resolved_top_k = _validate_positive_int(top_k, "top_k")
        resolved_candidate_k = _validate_positive_int(candidate_k, "candidate_k")
        resolved_reps = _validate_positive_int(repetitions, "repetitions")
        resolved_warmups = _validate_non_negative_int(warmup_runs, "warmup_runs")

        if not isinstance(warmup_query, str) or not warmup_query.strip():
            raise ValueError("warmup_query must be a non-empty string.")
        normalized_warmup_query = warmup_query.strip()

        k_list = [5, 10] if resolved_top_k >= 10 else [min(5, resolved_top_k), resolved_top_k]
        if resolved_top_k not in k_list:
            k_list.append(resolved_top_k)
        if include_recall_20:
            if resolved_top_k < 20:
                resolved_top_k = 20
            if 20 not in k_list:
                k_list.append(20)
        k_values = tuple(sorted(set(k for k in k_list if k <= resolved_top_k)))
        mrr_cutoff = min(10, resolved_top_k)

        if not self.benchmark_path.exists():
            raise EvaluationRunnerError(f"Benchmark file not found: {self.benchmark_path}")
        if not self.qrels_path.exists():
            raise EvaluationRunnerError(f"Qrels file not found: {self.qrels_path}")

        raw_benchmark = self.benchmark_path.read_bytes()
        raw_qrels = self.qrels_path.read_bytes()
        benchmark_sha256 = compute_sha256_bytes(raw_benchmark)
        qrels_sha256 = compute_sha256_bytes(raw_qrels)

        try:
            benchmark = json.loads(raw_benchmark.decode("utf-8"))
            qrels_data = load_qrels(self.qrels_path)
            qrels_map = validate_qrels(
                qrels_data,
                db_session=db_session,
                benchmark_path=self.benchmark_path,
            )
            answerable_questions, unanswerable_questions = _validate_benchmark_alignment(
                benchmark,
                qrels_data,
                qrels_map,
                benchmark_sha256=benchmark_sha256,
                require_reviewed=self.require_reviewed_qrels,
            )
            doc_count = int(
                db_session.execute(select(func.count(Document.id))).scalar_one()
            )
            chunk_count = int(
                db_session.execute(select(func.count(DocumentChunk.chunk_id))).scalar_one()
            )
        except (json.JSONDecodeError, QrelsError, SQLAlchemyError) as exc:
            raise EvaluationRunnerError(
                f"Evaluation pre-flight validation failed: {exc}"
            ) from exc

        resolved_run_name = (
            run_name.strip()
            if isinstance(run_name, str) and run_name.strip()
            else f"phase6_eval_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        )

        initial_config = {
            "methods": [m.value for m in resolved_methods],
            "top_k": resolved_top_k,
            "candidate_k": resolved_candidate_k,
            "k_values": list(k_values),
            "mrr_cutoff": mrr_cutoff,
            "repetitions": resolved_reps,
            "warmup_runs": resolved_warmups,
            "doc_id_filter": None,
            "gemini_called": False,
        }

        eval_run: EvaluationRun | None = None
        if persist_to_db:
            try:
                eval_run = EvaluationRun(
                    run_name=resolved_run_name,
                    status="running",
                    metrics={
                        "schema_version": "1.0.0",
                        "config": initial_config,
                        "benchmark_sha256": benchmark_sha256,
                        "qrels_sha256": qrels_sha256,
                    },
                )
                db_session.add(eval_run)
                db_session.commit()
            except SQLAlchemyError as exc:
                db_session.rollback()
                raise EvaluationRunnerError(
                    f"Failed to create evaluation_runs row: {exc}"
                ) from exc

        try:
            method_results: dict[str, Any] = {}
            for method in resolved_methods:
                method_results[method.value] = self._evaluate_method(
                    method=method,
                    db_session=db_session,
                    answerable_questions=answerable_questions,
                    unanswerable_questions=unanswerable_questions,
                    qrels_map=qrels_map,
                    top_k=resolved_top_k,
                    candidate_k=resolved_candidate_k,
                    k_values=k_values,
                    mrr_cutoff=mrr_cutoff,
                    repetitions=resolved_reps,
                    warmup_runs=resolved_warmups,
                    warmup_query=normalized_warmup_query,
                )

            payload: dict[str, Any] = {
                "schema_version": "1.0.0",
                "evaluation_run_id": (
                    str(eval_run.id) if isinstance(eval_run, EvaluationRun) else None
                ),
                "run_name": resolved_run_name,
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
                "benchmark_version": benchmark.get("version"),
                "benchmark_sha256": benchmark_sha256,
                "qrels_sha256": qrels_sha256,
                "qrels_reviewed": bool(qrels_data.get("reviewed")),
                "corpus": {
                    "documents": doc_count,
                    "chunks": chunk_count,
                },
                "counts": {
                    "answerable": len(answerable_questions),
                    "unanswerable": len(unanswerable_questions),
                    "relevant_chunk_ids": sum(
                        len(qrels_map[q["question_id"]]) for q in answerable_questions
                    ),
                },
                "config": initial_config,
                "methods": method_results,
            }

            if persist_to_db and eval_run is not None:
                eval_run.status = "completed"
                eval_run.metrics = payload
                db_session.commit()

            return payload

        except Exception as exc:
            if persist_to_db and eval_run is not None:
                run_uuid: uuid.UUID = eval_run.id
                try:
                    db_session.rollback()
                    persisted = db_session.get(EvaluationRun, run_uuid)
                    if persisted is not None:
                        persisted.status = "failed"
                        persisted.metrics = {
                            "schema_version": "1.0.0",
                            "run_name": resolved_run_name,
                            "config": initial_config,
                            "benchmark_sha256": benchmark_sha256,
                            "qrels_sha256": qrels_sha256,
                            "failed_at": datetime.now(timezone.utc).isoformat(),
                            "error": {
                                "type": type(exc).__name__,
                                "message": str(exc),
                            },
                        }
                        db_session.commit()
                except SQLAlchemyError:
                    db_session.rollback()

            if isinstance(exc, EvaluationRunnerError):
                raise
            if isinstance(exc, (RetrievalDispatcherError, ValueError)):
                raise EvaluationRunnerError(f"Evaluation failed: {exc}") from exc
            raise EvaluationRunnerError(f"Unexpected evaluation failure: {exc}") from exc
