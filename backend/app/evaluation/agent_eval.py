"""Phase 7 Agent vs. No-Agent benchmark evaluation harness (Stage 4)."""

from __future__ import annotations

import json
import logging
import random
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.agent.grader import BaseEvidenceGrader, GeminiEvidenceGrader
from app.agent.graph import create_benchmark_agent_workflow
from app.agent.rewriter import BaseQueryRewriter, GeminiQueryRewriter
from app.agent.state import DEFAULT_MAX_RETRIES, create_benchmark_initial_state
from app.citations.verifier import CitationVerifier
from app.db.models import Document, DocumentChunk, EvaluationRun
from app.evaluation.metrics import (
    evaluate_query_predictions,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_latencies,
)
from app.evaluation.qrels import (
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_QRELS_PATH,
    QrelsError,
    compute_sha256_bytes,
    load_qrels,
    validate_qrels,
)
from app.llm.base import BaseLLM, LLMConfigurationError
from app.llm.gemini import GeminiLLM
from app.retrieval.dense import RetrievedPassage
from app.retrieval.dispatcher import RetrievalDispatcher, RetrievalMethod
from app.retrieval.hybrid import DEFAULT_CANDIDATE_K

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_AGENT_EVAL_REPORT_PATH = REPO_ROOT / "docs" / "agent_evaluation_report.md"
DEFAULT_AGENT_EVAL_RUN_NAME = "phase7_agent_vs_baseline"
DEFAULT_AGENT_EVAL_TOP_K = 10
DEFAULT_AGENT_EVAL_CANDIDATE_K = DEFAULT_CANDIDATE_K
DEFAULT_AGENT_EVAL_WARMUP_QUERY = (
    "How does dense passage retrieval represent questions and passages?"
)
DEFAULT_TRANSIENT_RETRIES = 4
DEFAULT_BACKOFF_BASE_SECONDS = 2.0
DEFAULT_MAX_BACKOFF_SECONDS = 60.0

_BRACKET_CITATION_RE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_LEXICAL_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUMERIC_FACT_RE = re.compile(r"\d+(?:[.,]\d+)?%?")
_TRANSIENT_HTTP_CODES = {408, 429, 502, 503, 504}
_PERMANENT_HTTP_CODES = {400, 401, 403, 404, 422}
_TRANSIENT_STATUS_RE = re.compile(r"\b(?:408|429|502|503|504)\b")
_TRANSIENT_TEXT_MARKERS = (
    "resource_exhausted",
    "rate limit",
    "rate_limit",
    "quota",
    "too many requests",
    "service unavailable",
    "unavailable",
    "timed out",
    "timeout",
    "deadline exceeded",
)
_PERMANENT_TEXT_MARKERS = (
    "api key",
    "permission denied",
    "unauthenticated",
    "invalid argument",
    "malformed",
    "invalid json",
    "non-dictionary",
)
_RETRY_AFTER_TEXT_RE = re.compile(
    r"(?:retry[-_\s]*after[:=\s]+|retry\s+in\s+)(\d+(?:\.\d+)?)\s*s?",
    re.IGNORECASE,
)
_SECRET_REDACTION_RE = re.compile(r"(AIza[0-9A-Za-z_-]{10,}|Bearer\s+\S+)", re.IGNORECASE)

_JUDGE_SYSTEM_PROMPT = """You are an impartial RAG answer evaluation judge.

Compare the Candidate Answer against the Reference Expected Answer for the Question.
Evaluate strictly based on factual correctness and completeness relative to the reference answer.

Return ONLY valid JSON matching:
{
  "score": 0 | 1 | 2,
  "faithfulness_supported": true | false,
  "reason": "brief explanation"
}
Where score 2 = fully accurate & complete, 1 = partially accurate, 0 = incorrect or unsubstantiated."""


class AgentEvaluationError(RuntimeError):
    """Raised when Phase 7 evaluation pre-flight, execution, or persistence fails."""


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _strip_inline_citations(text: str) -> str:
    """Remove [1]-style citation brackets before computing lexical answer overlap."""
    stripped = _BRACKET_CITATION_RE.sub("", text)
    return re.sub(r"\s+", " ", stripped).strip()


def _lexical_tokens(text: str) -> list[str]:
    return _LEXICAL_TOKEN_RE.findall(_strip_inline_citations(text).lower())


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute multiset token F1 score between stripped answer and expected answer."""
    pred_tokens = _lexical_tokens(prediction)
    ref_tokens = _lexical_tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def compute_bigram_f1(prediction: str, reference: str) -> float:
    """Compute multiset token bigram F1 score between stripped answer and reference."""
    pred_tokens = _lexical_tokens(prediction)
    ref_tokens = _lexical_tokens(reference)
    if len(pred_tokens) < 2 or len(ref_tokens) < 2:
        return compute_token_f1(prediction, reference)
    pred_bg = list(zip(pred_tokens, pred_tokens[1:]))
    ref_bg = list(zip(ref_tokens, ref_tokens[1:]))
    common = sum((Counter(pred_bg) & Counter(ref_bg)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_bg)
    recall = common / len(ref_bg)
    return (2.0 * precision * recall) / (precision + recall)


def compute_numeric_and_fact_overlap(
    prediction: str,
    reference: str,
) -> dict[str, float | int | None]:
    """Compute recall of numeric figures and distinctive key terms in ``expected_answer``."""
    clean_pred = _strip_inline_citations(prediction).lower()
    clean_ref = _strip_inline_citations(reference).lower()

    ref_numbers = list(dict.fromkeys(_NUMERIC_FACT_RE.findall(clean_ref)))
    pred_numbers = set(_NUMERIC_FACT_RE.findall(clean_pred))

    numeric_recall: float | None = None
    if ref_numbers:
        matched_nums = sum(1 for num in ref_numbers if num in pred_numbers)
        numeric_recall = matched_nums / len(ref_numbers)

    # Key technical/content terms: numbers or words >= 5 chars.
    ref_tokens = _lexical_tokens(reference)
    pred_token_set = set(_lexical_tokens(prediction))
    key_terms = list(
        dict.fromkeys(
            tok for tok in ref_tokens if any(ch.isdigit() for ch in tok) or len(tok) >= 5
        )
    )
    if not key_terms:
        key_terms = list(dict.fromkeys(ref_tokens))

    key_fact_recall = (
        sum(1 for term in key_terms if term in pred_token_set) / len(key_terms)
        if key_terms
        else 0.0
    )

    return {
        "numeric_count": len(ref_numbers),
        "numeric_recall": numeric_recall,
        "key_fact_count": len(key_terms),
        "key_fact_recall": key_fact_recall,
    }


def _sanitize_log_message(message: str) -> str:
    return _SECRET_REDACTION_RE.sub("[REDACTED]", message)


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return chain


def _is_transient_gemini_error(exc: Exception) -> bool:
    """Return True only for transient HTTP 429/503/rate-limit/unavailable/timeout errors."""
    chain = _iter_exception_chain(exc)

    # First check explicit permanent failures anywhere in the exception chain.
    for item in chain:
        if isinstance(item, (LLMConfigurationError, ValueError, TypeError, json.JSONDecodeError)):
            return False
        code = getattr(item, "code", None)
        if code is None:
            code = getattr(item, "status_code", None)
        if isinstance(code, int) and code in _PERMANENT_HTTP_CODES:
            return False
        msg_lower = str(item).lower()
        if any(marker in msg_lower for marker in _PERMANENT_TEXT_MARKERS):
            return False

    for item in chain:
        if isinstance(item, TimeoutError) or "timeout" in type(item).__name__.lower():
            return True
        code = getattr(item, "code", None)
        if code is None:
            code = getattr(item, "status_code", None)
        if isinstance(code, int) and code in _TRANSIENT_HTTP_CODES:
            return True
        msg_lower = str(item).lower()
        if _TRANSIENT_STATUS_RE.search(msg_lower) or any(
            marker in msg_lower for marker in _TRANSIENT_TEXT_MARKERS
        ):
            return True

    return False


def _parse_retry_after_value(raw_value: Any) -> float | None:
    if raw_value is None or isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, (int, float)):
        val = float(raw_value)
        return val if val >= 0.0 else None
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return None
        try:
            val = float(text)
            return val if val >= 0.0 else None
        except ValueError:
            pass
        try:
            dt = parsedate_to_datetime(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            delta = (dt - datetime.now(timezone.utc)).total_seconds()
            return max(0.0, delta)
        except (TypeError, ValueError):
            return None
    return None


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    """Extract Retry-After delay (in seconds) from exception headers, attrs, or text."""
    for item in _iter_exception_chain(exc):
        for attr in ("retry_after", "retry_after_seconds"):
            parsed = _parse_retry_after_value(getattr(item, attr, None))
            if parsed is not None:
                return parsed

        for hdr_owner in (getattr(item, "response", None), item):
            headers = getattr(hdr_owner, "headers", None) if hdr_owner is not None else None
            if headers is not None and hasattr(headers, "items"):
                for k, v in headers.items():
                    if str(k).lower() == "retry-after":
                        parsed = _parse_retry_after_value(v)
                        if parsed is not None:
                            return parsed

        details = getattr(item, "details", None)
        if isinstance(details, Mapping):
            text_blob = json.dumps(details, default=str)
            match = _RETRY_AFTER_TEXT_RE.search(text_blob)
            if match:
                return _parse_retry_after_value(match.group(1))

        match = _RETRY_AFTER_TEXT_RE.search(str(item))
        if match:
            return _parse_retry_after_value(match.group(1))

    return None


class _GeminiCallManager:
    """Tracks per-query Gemini calls with pacing and bounded transient backoff."""

    def __init__(
        self,
        *,
        delay_seconds: float = 0.0,
        max_rate_limit_retries: int = DEFAULT_TRANSIENT_RETRIES,
        backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS,
        sleep_fn: Callable[[float], None] | None = None,
        jitter_fn: Callable[[], float] | None = None,
    ) -> None:
        self.delay_seconds = max(0.0, float(delay_seconds))
        self.max_rate_limit_retries = max(0, int(max_rate_limit_retries))
        self.backoff_base_seconds = max(0.0, float(backoff_base_seconds))
        self.max_backoff_seconds = max(0.0, float(max_backoff_seconds))
        self._sleep = sleep_fn or time.sleep
        self._jitter = jitter_fn or (lambda: random.uniform(0.0, 0.25))
        self._has_called = False
        self.reset_query_counts()

    def reset_query_counts(self) -> None:
        self.counts: dict[str, int] = {
            "generate": 0,
            "grade": 0,
            "rewrite": 0,
            "judge": 0,
        }
        self.errors: list[dict[str, str]] = []

    def total_for_query(self) -> int:
        return sum(self.counts.values())

    def _compute_sleep_seconds(self, exc: Exception, retry_attempt: int) -> float:
        exp_delay = self.backoff_base_seconds * (2 ** (retry_attempt - 1))
        try:
            jitter_frac = max(0.0, float(self._jitter()))
        except Exception:
            jitter_frac = 0.0
        jittered = exp_delay * (1.0 + jitter_frac)
        retry_after = _extract_retry_after_seconds(exc)
        raw_delay = max(jittered, retry_after) if retry_after is not None else jittered
        if self.max_backoff_seconds > 0.0:
            return min(self.max_backoff_seconds, max(0.0, raw_delay))
        return max(0.0, raw_delay)

    def invoke(self, stage: str, fn: Callable[[], Any]) -> Any:
        if self._has_called and self.delay_seconds > 0.0:
            self._sleep(self.delay_seconds)
        self._has_called = True

        attempt = 0
        while True:
            self.counts[stage] = self.counts.get(stage, 0) + 1
            try:
                return fn()
            except Exception as exc:
                if _is_transient_gemini_error(exc) and attempt < self.max_rate_limit_retries:
                    attempt += 1
                    wait_seconds = self._compute_sleep_seconds(exc, attempt)
                    logger.warning(
                        "Transient Gemini failure during stage='%s' (%s: %s); retry %d/%d after %.2fs.",
                        stage,
                        type(exc).__name__,
                        _sanitize_log_message(str(exc)),
                        attempt,
                        self.max_rate_limit_retries,
                        wait_seconds,
                    )
                    if wait_seconds > 0.0:
                        self._sleep(wait_seconds)
                    continue
                sanitized_msg = _sanitize_log_message(str(exc))
                logger.error(
                    "Gemini stage='%s' failed permanently or exhausted retries (%s: %s).",
                    stage,
                    type(exc).__name__,
                    sanitized_msg,
                )
                self.errors.append(
                    {
                        "stage": stage,
                        "type": type(exc).__name__,
                        "message": sanitized_msg,
                    }
                )
                raise


class _TrackedLLM(BaseLLM):
    def __init__(self, inner: BaseLLM, manager: _GeminiCallManager) -> None:
        self._inner = inner
        self._manager = manager

    def generate_answer(
        self,
        question: str,
        passages: Sequence[RetrievedPassage],
    ) -> str:
        return self._manager.invoke(
            "generate", lambda: self._inner.generate_answer(question, passages)
        )


class _TrackedGrader(BaseEvidenceGrader):
    def __init__(self, inner: BaseEvidenceGrader, manager: _GeminiCallManager) -> None:
        self._inner = inner
        self._manager = manager

    def grade(
        self,
        question: str,
        passages: Sequence[RetrievedPassage],
    ) -> Any:
        # Empty-passage checks do not call Gemini; track LLM invocations only when non-empty.
        if not passages:
            return self._inner.grade(question, passages)
        return self._manager.invoke(
            "grade", lambda: self._inner.grade(question, passages)
        )


class _TrackedRewriter(BaseQueryRewriter):
    def __init__(self, inner: BaseQueryRewriter, manager: _GeminiCallManager) -> None:
        self._inner = inner
        self._manager = manager

    def rewrite(
        self,
        original_question: str,
        current_query: str,
        query_history: Sequence[str],
        grade_reason: str,
    ) -> str:
        return self._manager.invoke(
            "rewrite",
            lambda: self._inner.rewrite(
                original_question, current_query, query_history, grade_reason
            ),
        )


def _strip_passage_text(passages: Sequence[RetrievedPassage]) -> dict[str, Any]:
    return {
        "chunk_ids": [str(p["chunk_id"]) for p in passages],
        "doc_ids": [str(p["doc_id"]) for p in passages],
        "pages": [int(p["page"]) for p in passages],
        "scores": [float(p["score"]) for p in passages],
    }


def _compute_abstention_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute both OK-only classification metrics and full benchmark coverage."""
    ok_records = [r for r in records if r.get("status") == "ok"]
    all_unans = [r for r in records if r.get("is_answerable") is False]
    all_ans = [r for r in records if r.get("is_answerable") is True]

    unans_ok = [r for r in ok_records if r.get("is_answerable") is False]
    ans_ok = [r for r in ok_records if r.get("is_answerable") is True]

    unans_errors = len(all_unans) - len(unans_ok)
    ans_errors = len(all_ans) - len(ans_ok)

    tp = sum(1 for r in unans_ok if r.get("abstained") is True)
    fn = sum(1 for r in unans_ok if r.get("abstained") is not True)
    fp = sum(1 for r in ans_ok if r.get("abstained") is True)
    tn = sum(1 for r in ans_ok if r.get("abstained") is not True)

    total_ok = tp + fn + fp + tn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_ok = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall_ok / (precision + recall_ok)) if (precision + recall_ok) > 0 else 0.0
    accuracy_ok = (tp + tn) / total_ok if total_ok > 0 else 0.0
    false_abstention_rate_ok = fp / len(ans_ok) if ans_ok else 0.0

    # Benchmark-level coverage (distinct from conventional OK-only recall).
    bench_unans_total = len(all_unans)
    bench_ans_total = len(all_ans)
    bench_total = len(records)
    unans_coverage = tp / bench_unans_total if bench_unans_total > 0 else 0.0
    unans_error_rate = unans_errors / bench_unans_total if bench_unans_total > 0 else 0.0
    ans_answered_coverage = tn / bench_ans_total if bench_ans_total > 0 else 0.0
    ans_false_abst_coverage = fp / bench_ans_total if bench_ans_total > 0 else 0.0
    ans_error_rate = ans_errors / bench_ans_total if bench_ans_total > 0 else 0.0

    return {
        # Flat compatibility keys + explicit denominators
        "benchmark_total_questions": bench_total,
        "evaluated_ok_count": total_ok,
        "error_excluded_count": bench_total - total_ok,
        "benchmark_unanswerable_total": bench_unans_total,
        "unanswerable_total": len(unans_ok),
        "unanswerable_errors": unans_errors,
        "correct_unanswerable_abstentions": tp,
        "unanswerable_hallucinated": fn,
        "unanswerable_abstention_rate": recall_ok,
        "unanswerable_abstention_coverage": unans_coverage,
        "benchmark_answerable_total": bench_ans_total,
        "answerable_total": len(ans_ok),
        "answerable_errors": ans_errors,
        "answered_answerable_count": tn,
        "false_abstentions": fp,
        "false_abstention_rate": false_abstention_rate_ok,
        "abstention_precision": precision,
        "abstention_recall": recall_ok,
        "abstention_f1": f1,
        "abstention_accuracy": accuracy_ok,
        # Structured breakdown separating OK-only metrics from benchmark coverage
        "successful_evaluation_metrics": {
            "denominator_total_ok": total_ok,
            "denominator_unanswerable_ok": len(unans_ok),
            "denominator_answerable_ok": len(ans_ok),
            "correct_unanswerable_abstentions": tp,
            "unanswerable_hallucinated": fn,
            "unanswerable_abstention_rate_ok": recall_ok,
            "false_abstentions": fp,
            "answered_answerable_count": tn,
            "false_abstention_rate_ok": false_abstention_rate_ok,
            "precision": precision,
            "recall": recall_ok,
            "f1": f1,
            "accuracy": accuracy_ok,
        },
        "benchmark_coverage": {
            "note": (
                "Benchmark coverage divides outcomes by all benchmark questions (including "
                "errored queries in the denominator); errors are never counted as abstentions or answers."
            ),
            "denominator_benchmark_total": bench_total,
            "denominator_benchmark_unanswerable": bench_unans_total,
            "denominator_benchmark_answerable": bench_ans_total,
            "evaluated_ok_unanswerable": len(unans_ok),
            "unanswerable_errors": unans_errors,
            "correct_unanswerable_abstentions": tp,
            "unanswerable_abstention_coverage": unans_coverage,
            "unanswerable_error_rate": unans_error_rate,
            "evaluated_ok_answerable": len(ans_ok),
            "answerable_errors": ans_errors,
            "false_abstentions": fp,
            "answered_answerable_count": tn,
            "answerable_answered_coverage": ans_answered_coverage,
            "answerable_false_abstention_coverage": ans_false_abst_coverage,
            "answerable_error_rate": ans_error_rate,
        },
    }


def _compute_citation_metrics(
    records: Sequence[Mapping[str, Any]],
    qrels_map: Mapping[str, list[str]],
) -> dict[str, Any]:
    """Compute provenance validity & page/chunk precision separately from faithfulness."""
    ok_generated = [
        r
        for r in records
        if r.get("status") == "ok" and r.get("did_generate") is True
    ]
    non_abstaining = [r for r in ok_generated if r.get("abstained") is not True]

    valid_answers = sum(
        1 for r in non_abstaining if r.get("verification", {}).get("is_valid") is True
    )
    removed_invalid_answers = sum(
        1
        for r in ok_generated
        if len(r.get("verification", {}).get("removed_invalid_citations") or []) > 0
    )
    provenance_failures = sum(
        1
        for r in ok_generated
        if r.get("verification", {}).get("provenance_valid") is False
    )
    uncited_flagged = sum(
        1
        for r in ok_generated
        if r.get("verification", {}).get("uncited_answer_flagged") is True
    )

    total_ans_citations = 0
    page_matches = 0
    qrels_chunk_matches = 0
    for r in records:
        if r.get("status") != "ok" or r.get("is_answerable") is not True:
            continue
        expected_doc = r["expected_doc_id"]
        expected_page = int(r["expected_page"])
        relevant_set = set(qrels_map.get(r["question_id"], []))
        for cit in r.get("citations") or []:
            total_ans_citations += 1
            if cit.get("doc_id") == expected_doc and int(cit.get("page", -1)) == expected_page:
                page_matches += 1
            if cit.get("chunk_id") in relevant_set:
                qrels_chunk_matches += 1

    return {
        "generated_attempt_count": len(ok_generated),
        "non_abstaining_answer_count": len(non_abstaining),
        "valid_citation_rate": (
            valid_answers / len(non_abstaining) if non_abstaining else 0.0
        ),
        "invalid_or_out_of_range_citation_rate": (
            removed_invalid_answers / len(ok_generated) if ok_generated else 0.0
        ),
        "citation_provenance_failure_rate": (
            provenance_failures / len(ok_generated) if ok_generated else 0.0
        ),
        "uncited_answer_rate": (
            uncited_flagged / len(ok_generated) if ok_generated else 0.0
        ),
        "total_answerable_citations": total_ans_citations,
        "citation_page_precision": (
            page_matches / total_ans_citations if total_ans_citations else 0.0
        ),
        "citation_qrels_chunk_precision": (
            qrels_chunk_matches / total_ans_citations if total_ans_citations else 0.0
        ),
        "note": (
            "Citation validity confirms chunk provenance and metadata integrity only; "
            "it does not verify semantic claim faithfulness."
        ),
    }


def _compute_answer_quality_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute deterministic lexical & key-fact metrics over answerable queries."""
    ans_ok = [
        r
        for r in records
        if r.get("status") == "ok" and r.get("is_answerable") is True
    ]
    if not ans_ok:
        return {
            "count": 0,
            "answered_count": 0,
            "mean_token_f1_all": 0.0,
            "mean_bigram_f1_all": 0.0,
            "mean_key_fact_recall_all": 0.0,
            "mean_numeric_recall": None,
            "mean_token_f1_answered_only": None,
            "mean_bigram_f1_answered_only": None,
        }

    token_f1s = [float(r["answer_quality"]["token_f1"]) for r in ans_ok]
    bigram_f1s = [float(r["answer_quality"]["bigram_f1"]) for r in ans_ok]
    fact_recalls = [float(r["answer_quality"]["key_fact_recall"]) for r in ans_ok]
    numeric_recalls = [
        float(r["answer_quality"]["numeric_recall"])
        for r in ans_ok
        if r["answer_quality"]["numeric_recall"] is not None
    ]

    answered = [r for r in ans_ok if r.get("abstained") is not True]
    judge_scores = [
        int(r["llm_judge"]["score"])
        for r in ans_ok
        if isinstance(r.get("llm_judge"), dict) and "score" in r["llm_judge"]
    ]

    result: dict[str, Any] = {
        "count": len(ans_ok),
        "answered_count": len(answered),
        "mean_token_f1_all": sum(token_f1s) / len(token_f1s),
        "mean_bigram_f1_all": sum(bigram_f1s) / len(bigram_f1s),
        "mean_key_fact_recall_all": sum(fact_recalls) / len(fact_recalls),
        "mean_numeric_recall": (
            sum(numeric_recalls) / len(numeric_recalls) if numeric_recalls else None
        ),
        "numeric_question_count": len(numeric_recalls),
        "mean_token_f1_answered_only": (
            sum(float(r["answer_quality"]["token_f1"]) for r in answered) / len(answered)
            if answered
            else None
        ),
        "mean_bigram_f1_answered_only": (
            sum(float(r["answer_quality"]["bigram_f1"]) for r in answered) / len(answered)
            if answered
            else None
        ),
    }
    if judge_scores:
        result["llm_judge"] = {
            "count": len(judge_scores),
            "mean_score_0_to_2": sum(judge_scores) / len(judge_scores),
        }
    return result


def _summarize_pipeline_records(
    *,
    pipeline_name: str,
    records: Sequence[dict[str, Any]],
    qrels_map: Mapping[str, list[str]],
    top_k: int,
) -> dict[str, Any]:
    error_records = [r for r in records if r.get("status") != "ok"]
    ok_records = [r for r in records if r.get("status") == "ok"]
    ans_ok = [r for r in ok_records if r.get("is_answerable") is True]

    k_values = (5, 10) if top_k >= 10 else (min(5, top_k), top_k)
    mrr_cutoff = min(10, top_k)

    # 1. Final-attempt retrieval quality
    final_metric_inputs = [
        {
            "question_id": r["question_id"],
            "question_type": r["question_type"],
            "retrieved_chunk_ids": r["retrieval"]["final_chunk_ids"],
            "relevant_chunk_ids": qrels_map[r["question_id"]],
        }
        for r in ans_ok
    ]
    final_retrieval_metrics = (
        evaluate_query_predictions(
            final_metric_inputs, k_values=k_values, mrr_cutoff=mrr_cutoff
        )
        if final_metric_inputs
        else {"count": 0}
    )

    summary: dict[str, Any] = {
        "pipeline": pipeline_name,
        "total_questions": len(records),
        "completed_questions": len(ok_records),
        "error_count": len(error_records),
        "errors": [
            {
                "question_id": r["question_id"],
                "error": r.get("error"),
            }
            for r in error_records
        ],
        "retrieval_final_attempt": final_retrieval_metrics,
        "answer_quality": _compute_answer_quality_metrics(records),
        "citation_quality": _compute_citation_metrics(records, qrels_map),
        "abstention_quality": _compute_abstention_metrics(records),
    }

    # Agent cumulative pool & retry metrics cleanly separated from final-attempt metrics.
    if pipeline_name == "agent":
        pool_metric_inputs = [
            {
                "question_id": r["question_id"],
                "question_type": r["question_type"],
                "retrieved_chunk_ids": r["retrieval"]["pool_chunk_ids"],
                "relevant_chunk_ids": qrels_map[r["question_id"]],
            }
            for r in ans_ok
        ]
        pool_metrics = (
            evaluate_query_predictions(
                pool_metric_inputs, k_values=k_values, mrr_cutoff=mrr_cutoff
            )
            if pool_metric_inputs
            else {"count": 0}
        )
        # Also include full-pool uncutoff recall across all attempts regardless of K.
        if ans_ok:
            full_recalls = [
                len(set(r["retrieval"]["pool_chunk_ids"]) & set(qrels_map[r["question_id"]]))
                / len(qrels_map[r["question_id"]])
                for r in ans_ok
            ]
            pool_metrics["full_pool_recall"] = sum(full_recalls) / len(full_recalls)

        summary["retrieval_cumulative_pool"] = pool_metrics

        retry_ans = [r for r in ans_ok if r["agent"]["retry_count"] > 0]
        first_pass_ok = sum(
            1
            for r in ans_ok
            if r["agent"]["retry_count"] == 0 and r.get("abstained") is not True
        )
        recovered = sum(
            1
            for r in retry_ans
            if r["agent"]["evidence_grade"] == "sufficient" and r.get("abstained") is not True
        )
        attempts_all = [r["agent"]["retrieval_attempts"] for r in ok_records]
        summary["agent_retry_diagnostics"] = {
            "answerable_first_pass_sufficiency_rate": (
                first_pass_ok / len(ans_ok) if ans_ok else 0.0
            ),
            "answerable_retry_triggered_rate": (
                len(retry_ans) / len(ans_ok) if ans_ok else 0.0
            ),
            "answerable_retry_recovery_rate": (
                recovered / len(retry_ans) if retry_ans else 0.0
            ),
            "avg_retrieval_attempts_all": (
                sum(attempts_all) / len(attempts_all) if attempts_all else 0.0
            ),
            "avg_retrieval_attempts_answerable": (
                sum(r["agent"]["retrieval_attempts"] for r in ans_ok) / len(ans_ok)
                if ans_ok
                else 0.0
            ),
        }

    # Latency & Gemini cost across completed queries (and call counts across all attempted)
    lat_values = [float(r["total_latency_ms"]) for r in ok_records]
    summary["latency"] = {
        "total_ms": (
            summarize_latencies(lat_values)
            if lat_values
            else {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
        ),
        "per_stage_ms": {},
    }

    stage_buckets: dict[str, list[float]] = {}
    for r in ok_records:
        for stage_name, values in (r.get("stage_latencies_ms") or {}).items():
            stage_buckets.setdefault(stage_name, []).extend(float(v) for v in values)
    for stage_name, values in sorted(stage_buckets.items()):
        if values:
            summary["latency"]["per_stage_ms"][stage_name] = summarize_latencies(values)

    total_calls = Counter()
    for r in records:
        for k, v in (r.get("gemini_calls") or {}).items():
            total_calls[k] += int(v)
    total_all = sum(total_calls.values())
    summary["gemini_cost"] = {
        "total_calls": total_all,
        "avg_calls_per_query": total_all / len(records) if records else 0.0,
        "calls_by_stage": {
            "generate": total_calls["generate"],
            "grade": total_calls["grade"],
            "rewrite": total_calls["rewrite"],
            "judge": total_calls["judge"],
        },
    }

    summary["per_question"] = list(records)
    return summary


def _compute_paired_comparison(
    *,
    no_agent_records: Sequence[dict[str, Any]],
    agent_records: Sequence[dict[str, Any]],
    qrels_map: Mapping[str, list[str]],
    top_k: int,
) -> dict[str, Any]:
    """Compute paired metrics over the intersection of OK queries across both pipelines."""
    na_by_id = {r["question_id"]: r for r in no_agent_records}
    ag_by_id = {r["question_id"]: r for r in agent_records}
    ordered_ids = [r["question_id"] for r in no_agent_records]

    excluded_na = [qid for qid in ordered_ids if na_by_id[qid].get("status") != "ok"]
    excluded_ag = [qid for qid in ordered_ids if ag_by_id[qid].get("status") != "ok"]
    excluded_union = sorted(set(excluded_na) | set(excluded_ag))
    excluded_set = set(excluded_union)

    common_ok_ids = [qid for qid in ordered_ids if qid not in excluded_set]
    common_ans_ids = [
        qid for qid in common_ok_ids if na_by_id[qid].get("is_answerable") is True
    ]
    common_unans_ids = [
        qid for qid in common_ok_ids if na_by_id[qid].get("is_answerable") is False
    ]

    na_common = [na_by_id[qid] for qid in common_ok_ids]
    ag_common = [ag_by_id[qid] for qid in common_ok_ids]

    k_values = (5, 10) if top_k >= 10 else (min(5, top_k), top_k)
    mrr_cutoff = min(10, top_k)

    def _retrieval_block(records_subset: Sequence[dict[str, Any]], pool_key: str) -> dict[str, Any]:
        inputs = [
            {
                "question_id": r["question_id"],
                "question_type": r["question_type"],
                "retrieved_chunk_ids": r["retrieval"][pool_key],
                "relevant_chunk_ids": qrels_map[r["question_id"]],
            }
            for r in records_subset
            if r.get("is_answerable") is True
        ]
        if not inputs:
            return {"count": 0}
        out = evaluate_query_predictions(inputs, k_values=k_values, mrr_cutoff=mrr_cutoff)
        if pool_key == "pool_chunk_ids":
            full_recalls = [
                len(set(r["retrieval"]["pool_chunk_ids"]) & set(qrels_map[r["question_id"]]))
                / len(qrels_map[r["question_id"]])
                for r in records_subset
                if r.get("is_answerable") is True
            ]
            out["full_pool_recall"] = sum(full_recalls) / len(full_recalls)
        return out

    na_ret = _retrieval_block(na_common, "final_chunk_ids")
    ag_ret_final = _retrieval_block(ag_common, "final_chunk_ids")
    ag_ret_pool = _retrieval_block(ag_common, "pool_chunk_ids")

    return {
        "has_pipeline_errors": bool(excluded_union),
        "common_ok_question_count": len(common_ok_ids),
        "common_answerable_count": len(common_ans_ids),
        "common_unanswerable_count": len(common_unans_ids),
        "common_question_ids": common_ok_ids,
        "excluded_question_ids": {
            "no_agent": excluded_na,
            "agent": excluded_ag,
            "union": excluded_union,
        },
        "no_agent": {
            "retrieval": na_ret,
            "answer_quality": _compute_answer_quality_metrics(na_common),
            "abstention_quality": _compute_abstention_metrics(na_common),
        },
        "agent": {
            "retrieval_final_attempt": ag_ret_final,
            "retrieval_cumulative_pool": ag_ret_pool,
            "answer_quality": _compute_answer_quality_metrics(ag_common),
            "abstention_quality": _compute_abstention_metrics(ag_common),
        },
    }


def render_agent_eval_markdown_report(result: Mapping[str, Any]) -> str:
    """Render side-by-side Agent vs. No-Agent Phase 7 comparison Markdown."""
    cfg = result["config"]
    corpus = result["corpus"]
    counts = result["counts"]
    no_agent = result["pipelines"]["no_agent"]
    agent = result["pipelines"]["agent"]
    paired = result.get("paired_comparison")
    run_status = result.get("run_status") or (
        "completed_with_errors"
        if (no_agent.get("error_count", 0) or agent.get("error_count", 0))
        else "completed"
    )

    def _fmt(val: Any, digits: int = 4) -> str:
        return f"{float(val):.{digits}f}" if isinstance(val, (int, float)) else "—"

    na_ret = no_agent["retrieval_final_attempt"]
    ag_ret = agent["retrieval_final_attempt"]
    ag_pool = agent["retrieval_cumulative_pool"]
    na_ans = no_agent["answer_quality"]
    ag_ans = agent["answer_quality"]
    na_cit = no_agent["citation_quality"]
    ag_cit = agent["citation_quality"]
    na_abs = no_agent["abstention_quality"]
    ag_abs = agent["abstention_quality"]

    lines = [
        "# RetrieveIQ — Phase 7: Agent vs. No-Agent Evaluation Report",
        "",
        f"> **Scope:** Evaluates RetrieveIQ's single-pass `hybrid_rerank` RAG baseline (`no_agent`) "
        f"against the LangGraph agent (`agent`) on RetrieveIQ's **{corpus['documents']}-paper, {corpus['chunks']:,}-chunk "
        f"benchmark** (`{counts['answerable']}` answerable questions / `{counts['relevant_chunk_ids']}` "
        f"audited qrels + `{counts['unanswerable']}` unanswerable questions).",
        "",
        "## 1. Configuration & Provenance",
        "",
        f"- **Run Name / ID / Status:** `{result['run_name']}` / `{result.get('evaluation_run_id') or 'dry-run'}` / `{run_status}`",
        f"- **Timestamp (UTC):** `{result['evaluated_at']}`",
        f"- **Benchmark / Qrels SHA-256:** `{result['benchmark_sha256'][:12]}...` / `{result['qrels_sha256'][:12]}...` (`reviewed={result['qrels_reviewed']}`)",
        f"- **Retrieval Method:** `{cfg['retrieval_method']}` (`top_k={cfg['top_k']}`, `candidate_k={cfg['candidate_k']}`, `doc_id=None`)",
        f"- **LLM / Agent Settings:** model=`{cfg['gemini_model']}`, `max_retries={cfg['max_retries']}`, `score_threshold={cfg['score_threshold']}`, `skip_judge={cfg['skip_judge']}`",
        f"- **Warm-Up Isolated:** `{result['warmup']['first_warmup_ms']:.1f} ms` prior to steady-state timing",
        "",
        "## 2. All-Successful-Questions Side-by-Side Comparison",
        "",
        f"> Note: Per-pipeline OK subsets — `no_agent`: `n={no_agent['completed_questions']}/{no_agent['total_questions']}` "
        f"(answerable OK `n={na_ret.get('count', 0)}`, unanswerable OK `n={na_abs.get('unanswerable_total', 0)}`); "
        f"`agent`: `n={agent['completed_questions']}/{agent['total_questions']}` "
        f"(answerable OK `n={ag_ret.get('count', 0)}`, unanswerable OK `n={ag_abs.get('unanswerable_total', 0)}`).",
        "",
        "| Metric (Denominator) | No-Agent (`no_agent`) | Agent (`agent` Final Attempt) | Agent (`agent` Cumulative Pool) |",
        "| :--- | :---: | :---: | :---: |",
    ]

    mrr_k = min(10, int(cfg.get("top_k", 10)))
    for label, key in (
        ("Recall@5 (OK answerable)", "recall_at_5"),
        ("Recall@10 (OK answerable)", "recall_at_10"),
        ("Hit@5 (OK answerable)", "hit_at_5"),
        ("Hit@10 (OK answerable)", "hit_at_10"),
        (f"MRR@{mrr_k} (OK answerable)", f"mrr_at_{mrr_k}"),
    ):
        lines.append(
            f"| {label} | {_fmt(na_ret.get(key))} | {_fmt(ag_ret.get(key))} | {_fmt(ag_pool.get(key))} |"
        )
    lines.append(
        f"| Full-Pool Recall (OK answerable, all attempts) | — | — | {_fmt(ag_pool.get('full_pool_recall'))} |"
    )

    for label, key in (
        ("Answer Token F1 (OK answerable)", "mean_token_f1_all"),
        ("Answer Bigram F1 (OK answerable)", "mean_bigram_f1_all"),
        ("Answer Key-Fact Recall (OK answerable)", "mean_key_fact_recall_all"),
        ("Answer Numeric Recall (OK numeric)", "mean_numeric_recall"),
        ("Answer Token F1 (answered OK only)", "mean_token_f1_answered_only"),
    ):
        lines.append(f"| {label} | {_fmt(na_ans.get(key))} | {_fmt(ag_ans.get(key))} | — |")

    for label, key in (
        ("Valid Citation Rate (non-abstaining OK)", "valid_citation_rate"),
        ("Invalid/Out-of-Range Citation Rate (gen OK)", "invalid_or_out_of_range_citation_rate"),
        ("Provenance Failure Rate (gen OK)", "citation_provenance_failure_rate"),
        ("Uncited Answer Rate (gen OK)", "uncited_answer_rate"),
        ("Citation Page Precision (emitted ans citations)", "citation_page_precision"),
        ("Citation Qrels Chunk Precision (emitted ans citations)", "citation_qrels_chunk_precision"),
    ):
        lines.append(f"| {label} | {_fmt(na_cit.get(key))} | {_fmt(ag_cit.get(key))} | — |")

    for label, key in (
        ("Unanswerable OK Evaluated / Total", "unanswerable_total"),
        ("Unanswerable Correct Abstentions", "correct_unanswerable_abstentions"),
        ("Unanswerable Errors (excluded from OK)", "unanswerable_errors"),
        ("Unanswerable Abstention Rate (OK recall)", "unanswerable_abstention_rate"),
        ("Unanswerable Benchmark Coverage (TP / all unans)", "unanswerable_abstention_coverage"),
        ("Answerable OK Evaluated / Total", "answerable_total"),
        ("Answerable Errors (excluded from OK)", "answerable_errors"),
        ("Answerable False Abstentions", "false_abstentions"),
        ("False Abstention Rate (OK answerable)", "false_abstention_rate"),
        ("Abstention Precision (OK)", "abstention_precision"),
        ("Abstention Recall (OK)", "abstention_recall"),
        ("Abstention F1 (OK)", "abstention_f1"),
        ("Abstention Overall Accuracy (OK)", "abstention_accuracy"),
    ):
        v1 = str(na_abs.get(key)) if isinstance(na_abs.get(key), int) else _fmt(na_abs.get(key))
        v2 = str(ag_abs.get(key)) if isinstance(ag_abs.get(key), int) else _fmt(ag_abs.get(key))
        lines.append(f"| {label} | {v1} | {v2} | — |")

    na_lat = no_agent["latency"]["total_ms"]
    ag_lat = agent["latency"]["total_ms"]
    na_cost = no_agent["gemini_cost"]
    ag_cost = agent["gemini_cost"]
    lines.extend(
        [
            f"| Avg Total Latency (ms, OK queries) | {_fmt(na_lat.get('mean_ms'), 2)} | {_fmt(ag_lat.get('mean_ms'), 2)} | — |",
            f"| P50 Latency (ms, OK queries) | {_fmt(na_lat.get('p50_ms'), 2)} | {_fmt(ag_lat.get('p50_ms'), 2)} | — |",
            f"| P95 Latency (ms, OK queries) | {_fmt(na_lat.get('p95_ms'), 2)} | {_fmt(ag_lat.get('p95_ms'), 2)} | — |",
            f"| Gemini Calls / Query (all attempted) | {_fmt(na_cost.get('avg_calls_per_query'), 2)} | {_fmt(ag_cost.get('avg_calls_per_query'), 2)} | — |",
            f"| Total Gemini Calls | {na_cost.get('total_calls', 0)} | {ag_cost.get('total_calls', 0)} | — |",
            f"| Pipeline Errors (excluded from OK) | {no_agent.get('error_count', 0)} | {agent.get('error_count', 0)} | — |",
        ]
    )

    if isinstance(paired, Mapping):
        p_na = paired["no_agent"]
        p_ag_final = paired["agent"]["retrieval_final_attempt"]
        p_ag_pool = paired["agent"]["retrieval_cumulative_pool"]
        p_ag_ans = paired["agent"]["answer_quality"]
        lines.extend(
            [
                "",
                "## 3. Paired Common-Subset Comparison (Intersection of OK Queries)",
                "",
                f"- **Common OK Questions:** `{paired['common_ok_question_count']}` "
                f"(answerable=`{paired['common_answerable_count']}`, unanswerable=`{paired['common_unanswerable_count']}`)",
                f"- **Excluded from Paired Set (`no_agent`):** `{paired['excluded_question_ids']['no_agent']}`",
                f"- **Excluded from Paired Set (`agent`):** `{paired['excluded_question_ids']['agent']}`",
                "",
                "| Paired Metric | No-Agent | Agent (Final Attempt) | Agent (Cumulative Pool) |",
                "| :--- | :---: | :---: | :---: |",
                f"| Paired Recall@5 (`n={paired['common_answerable_count']}`) | {_fmt(p_na['retrieval'].get('recall_at_5'))} | {_fmt(p_ag_final.get('recall_at_5'))} | {_fmt(p_ag_pool.get('recall_at_5'))} |",
                f"| Paired Recall@10 (`n={paired['common_answerable_count']}`) | {_fmt(p_na['retrieval'].get('recall_at_10'))} | {_fmt(p_ag_final.get('recall_at_10'))} | {_fmt(p_ag_pool.get('recall_at_10'))} |",
                f"| Paired MRR@{mrr_k} (`n={paired['common_answerable_count']}`) | {_fmt(p_na['retrieval'].get(f'mrr_at_{mrr_k}'))} | {_fmt(p_ag_final.get(f'mrr_at_{mrr_k}'))} | {_fmt(p_ag_pool.get(f'mrr_at_{mrr_k}'))} |",
                f"| Paired Answer Token F1 (`n={paired['common_answerable_count']}`) | {_fmt(p_na['answer_quality'].get('mean_token_f1_all'))} | {_fmt(p_ag_ans.get('mean_token_f1_all'))} | — |",
            ]
        )

    lines.extend(
        [
            "",
            "## 4. Agent Retry & Stage Latency Breakdown",
            "",
            f"- **First-Pass Sufficiency Rate (OK answerable):** {_fmt(agent['agent_retry_diagnostics']['answerable_first_pass_sufficiency_rate'])}",
            f"- **Retry-Triggered Rate (OK answerable):** {_fmt(agent['agent_retry_diagnostics']['answerable_retry_triggered_rate'])}",
            f"- **Retry Recovery Rate (among retried OK answerable):** {_fmt(agent['agent_retry_diagnostics']['answerable_retry_recovery_rate'])}",
            f"- **Avg Retrieval Attempts / Question (OK all / OK answerable):** "
            f"{_fmt(agent['agent_retry_diagnostics']['avg_retrieval_attempts_all'], 2)} / "
            f"{_fmt(agent['agent_retry_diagnostics']['avg_retrieval_attempts_answerable'], 2)}",
            f"- **Agent Gemini Calls Breakdown:** generate={ag_cost['calls_by_stage']['generate']}, "
            f"grade={ag_cost['calls_by_stage']['grade']}, rewrite={ag_cost['calls_by_stage']['rewrite']}, "
            f"judge={ag_cost['calls_by_stage']['judge']}",
            "",
            "## 5. Limitations & Interpretation Notes",
            "",
            "- **Deterministic answer overlap:** Token/Bigram F1 and key-fact recall measure lexical agreement with `expected_answer` after stripping `[N]` citation tags; valid paraphrases can score lower than verbatim excerpts.",
            "- **Provenance vs. faithfulness:** `valid_citation_rate` verifies that cited chunks actually came from retrieved/accepted context with intact `chunk_id`, `doc_id`, and `page` metadata; provenance validity does not prove semantic entailment.",
            "- **OK-only recall vs. benchmark coverage:** Abstention classification recall excludes errored queries from its denominator, whereas benchmark coverage divides by all benchmark unanswerable/answerable questions so errors are never disguised as 100% abstention coverage.",
            "- **Benchmark scale:** Results reflect RetrieveIQ's 9-paper, 2,008-chunk corpus and single-page audited qrels.",
        ]
    )
    return "\n".join(lines) + "\n"


def save_agent_eval_markdown_report(
    result: Mapping[str, Any],
    output_path: Path = DEFAULT_AGENT_EVAL_REPORT_PATH,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_agent_eval_markdown_report(result), encoding="utf-8")
    return output_path


class AgentComparisonEvaluator:
    """Compares single-pass RAG baseline vs. LangGraph agent fairly on all 52 questions."""

    def __init__(
        self,
        dispatcher: RetrievalDispatcher | Any | None = None,
        *,
        llm: BaseLLM | Any | None = None,
        grader: BaseEvidenceGrader | None = None,
        rewriter: BaseQueryRewriter | None = None,
        verifier: CitationVerifier | None = None,
        judge_llm: GeminiLLM | Any | None = None,
        benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
        qrels_path: Path = DEFAULT_QRELS_PATH,
        delay_seconds: float = 0.0,
        max_rate_limit_retries: int = DEFAULT_TRANSIENT_RETRIES,
        backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS,
        timer: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        jitter_fn: Callable[[], float] | None = None,
    ) -> None:
        self.dispatcher = dispatcher if dispatcher is not None else RetrievalDispatcher()
        self.llm = llm if llm is not None else GeminiLLM()
        self.grader = grader if grader is not None else GeminiEvidenceGrader()
        self.rewriter = rewriter if rewriter is not None else GeminiQueryRewriter()
        self.verifier = verifier if verifier is not None else CitationVerifier()
        self.judge_llm = judge_llm
        self.benchmark_path = Path(benchmark_path)
        self.qrels_path = Path(qrels_path)
        self.delay_seconds = float(delay_seconds)
        self.max_rate_limit_retries = int(max_rate_limit_retries)
        self.backoff_base_seconds = float(backoff_base_seconds)
        self.max_backoff_seconds = float(max_backoff_seconds)
        self._timer = timer or time.perf_counter
        self._sleep_fn = sleep_fn
        self._jitter_fn = jitter_fn

    def _run_optional_judge(
        self,
        *,
        question: str,
        expected_answer: str,
        candidate_answer: str,
        call_manager: _GeminiCallManager,
    ) -> dict[str, Any]:
        judge_target = self.judge_llm if self.judge_llm is not None else self.llm
        prompt = (
            f"Question: {question}\n\n"
            f"Reference Expected Answer: {expected_answer}\n\n"
            f"Candidate Answer: {candidate_answer}\n\n"
            "Respond with JSON only:"
        )
        raw = call_manager.invoke(
            "judge",
            lambda: judge_target.generate_text(
                system_prompt=_JUDGE_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.M).strip()
        payload = json.loads(cleaned)
        return {
            "score": int(payload["score"]),
            "faithfulness_supported": bool(payload.get("faithfulness_supported", False)),
            "reason": str(payload.get("reason", "")),
        }

    def _evaluate_no_agent_question(
        self,
        question_rec: Mapping[str, Any],
        *,
        db_session: Session,
        top_k: int,
        candidate_k: int,
        call_manager: _GeminiCallManager,
        skip_judge: bool,
    ) -> dict[str, Any]:
        call_manager.reset_query_counts()
        qid = question_rec["question_id"]
        question = question_rec["question"]
        is_answerable = bool(question_rec.get("is_answerable"))
        expected_answer = question_rec.get("expected_answer", "")

        stage_latencies: dict[str, list[float]] = {}
        t_start = self._timer()
        try:
            t_r0 = self._timer()
            passages = list(
                self.dispatcher.retrieve_unrestricted_for_benchmark(
                    method=RetrievalMethod.HYBRID_RERANK.value,
                    question=question,
                    db_session=db_session,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    doc_id=None,
                    trusted_benchmark=True,
                )
            )
            stage_latencies["retrieve"] = [max(0.0, (self._timer() - t_r0) * 1000.0)]

            pool = {p["chunk_id"]: p for p in passages}
            if not passages:
                total_ms = max(0.0, (self._timer() - t_start) * 1000.0)
                verified_answer = self.verifier.abstention_answer
                abstained = True
                did_generate = False
                citations: list[dict[str, Any]] = []
                ver_meta = {
                    "is_valid": True,
                    "provenance_valid": True,
                    "removed_invalid_citations": [],
                    "uncited_answer_flagged": False,
                    "abstained_by_verifier": False,
                }
            else:
                tracked_llm = _TrackedLLM(self.llm, call_manager)
                t_g0 = self._timer()
                raw_answer = tracked_llm.generate_answer(question, passages)
                stage_latencies["generate"] = [max(0.0, (self._timer() - t_g0) * 1000.0)]

                t_v0 = self._timer()
                ver = self.verifier.verify(
                    raw_answer,
                    supplied_passages=passages,
                    retrieved_chunk_pool=pool,
                )
                stage_latencies["verify_citations"] = [
                    max(0.0, (self._timer() - t_v0) * 1000.0)
                ]

                verified_answer = ver["verified_answer"]
                citations = list(ver["citations"])
                did_generate = True
                abstained = bool(
                    ver["abstained_by_verifier"] or ver["diagnostics"].get("llm_abstained")
                )
                ver_meta = {
                    "is_valid": bool(ver["is_valid"]),
                    "provenance_valid": bool(ver["provenance_valid"]),
                    "removed_invalid_citations": list(ver["removed_invalid_citations"]),
                    "uncited_answer_flagged": bool(ver["uncited_answer_flagged"]),
                    "abstained_by_verifier": bool(ver["abstained_by_verifier"]),
                }

            total_ms = max(0.0, (self._timer() - t_start) * 1000.0)
            answer_quality = None
            llm_judge = None
            if is_answerable:
                if abstained:
                    answer_quality = {
                        "token_f1": 0.0,
                        "bigram_f1": 0.0,
                        "numeric_count": compute_numeric_and_fact_overlap("", expected_answer)["numeric_count"],
                        "numeric_recall": 0.0 if compute_numeric_and_fact_overlap("", expected_answer)["numeric_count"] else None,
                        "key_fact_count": compute_numeric_and_fact_overlap("", expected_answer)["key_fact_count"],
                        "key_fact_recall": 0.0,
                    }
                else:
                    overlap = compute_numeric_and_fact_overlap(verified_answer, expected_answer)
                    answer_quality = {
                        "token_f1": compute_token_f1(verified_answer, expected_answer),
                        "bigram_f1": compute_bigram_f1(verified_answer, expected_answer),
                        **overlap,
                    }
                    if not skip_judge:
                        llm_judge = self._run_optional_judge(
                            question=question,
                            expected_answer=expected_answer,
                            candidate_answer=verified_answer,
                            call_manager=call_manager,
                        )

            extracted = _strip_passage_text(passages)
            return {
                "question_id": qid,
                "question_type": question_rec.get("question_type"),
                "is_answerable": is_answerable,
                "expected_doc_id": question_rec.get("doc_id"),
                "expected_page": question_rec.get("page_number"),
                "status": "ok",
                "abstained": abstained,
                "did_generate": did_generate,
                "citations": citations,
                "verification": ver_meta,
                "retrieval": {
                    "final_chunk_ids": extracted["chunk_ids"],
                    "final_doc_ids": extracted["doc_ids"],
                    "final_pages": extracted["pages"],
                    "final_scores": extracted["scores"],
                    "pool_chunk_ids": extracted["chunk_ids"],
                },
                "answer_quality": answer_quality,
                "llm_judge": llm_judge,
                "total_latency_ms": total_ms,
                "stage_latencies_ms": stage_latencies,
                "gemini_calls": dict(call_manager.counts),
            }
        except Exception as exc:
            total_ms = max(0.0, (self._timer() - t_start) * 1000.0)
            return {
                "question_id": qid,
                "question_type": question_rec.get("question_type"),
                "is_answerable": is_answerable,
                "expected_doc_id": question_rec.get("doc_id"),
                "expected_page": question_rec.get("page_number"),
                "status": "error",
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "call_errors": list(call_manager.errors),
                },
                "total_latency_ms": total_ms,
                "stage_latencies_ms": stage_latencies,
                "gemini_calls": dict(call_manager.counts),
            }

    def _evaluate_agent_question(
        self,
        question_rec: Mapping[str, Any],
        *,
        db_session: Session,
        top_k: int,
        candidate_k: int,
        max_retries: int,
        call_manager: _GeminiCallManager,
        skip_judge: bool,
    ) -> dict[str, Any]:
        call_manager.reset_query_counts()
        qid = question_rec["question_id"]
        question = question_rec["question"]
        is_answerable = bool(question_rec.get("is_answerable"))
        expected_answer = question_rec.get("expected_answer", "")

        tracked_llm = _TrackedLLM(self.llm, call_manager)
        tracked_grader = _TrackedGrader(self.grader, call_manager)
        tracked_rewriter = _TrackedRewriter(self.rewriter, call_manager)

        graph = create_benchmark_agent_workflow(
            dispatcher=self.dispatcher,
            grader=tracked_grader,
            rewriter=tracked_rewriter,
            llm=tracked_llm,
            verifier=self.verifier,
            timer=self._timer,
            trusted_benchmark=True,
        )

        t_start = self._timer()
        try:
            final_state = graph.invoke(
                create_benchmark_initial_state(
                    question,
                    retrieval_method=RetrievalMethod.HYBRID_RERANK.value,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    max_retries=max_retries,
                    trusted_benchmark=True,
                ),
                config={"configurable": {"db_session": db_session}},
            )

            # Never mask grader/rewriter API failures inside node fail-safe as successful abstentions.
            if call_manager.errors:
                first_err = call_manager.errors[-1]
                raise RuntimeError(
                    f"Agent stage '{first_err['stage']}' failed with {first_err['type']}: {first_err['message']}"
                )

            total_ms = max(0.0, (self._timer() - t_start) * 1000.0)
            current_passages = list(final_state.get("current_passages") or [])
            accepted_passages = list(final_state.get("accepted_passages") or [])
            pool = dict(final_state.get("retrieved_chunk_pool") or {})
            verified_answer = final_state.get("final_answer", "")
            citations = list(final_state.get("citations") or [])
            abstained = bool(final_state.get("abstained"))
            did_generate = bool(final_state.get("raw_answer"))
            ver_report = dict(final_state.get("verification_report") or {})

            answer_quality = None
            llm_judge = None
            if is_answerable:
                if abstained:
                    overlap_empty = compute_numeric_and_fact_overlap("", expected_answer)
                    answer_quality = {
                        "token_f1": 0.0,
                        "bigram_f1": 0.0,
                        "numeric_count": overlap_empty["numeric_count"],
                        "numeric_recall": 0.0 if overlap_empty["numeric_count"] else None,
                        "key_fact_count": overlap_empty["key_fact_count"],
                        "key_fact_recall": 0.0,
                    }
                else:
                    overlap = compute_numeric_and_fact_overlap(verified_answer, expected_answer)
                    answer_quality = {
                        "token_f1": compute_token_f1(verified_answer, expected_answer),
                        "bigram_f1": compute_bigram_f1(verified_answer, expected_answer),
                        **overlap,
                    }
                    if not skip_judge:
                        llm_judge = self._run_optional_judge(
                            question=question,
                            expected_answer=expected_answer,
                            candidate_answer=verified_answer,
                            call_manager=call_manager,
                        )

            extracted_final = _strip_passage_text(current_passages)
            extracted_pool = _strip_passage_text(list(pool.values()))
            return {
                "question_id": qid,
                "question_type": question_rec.get("question_type"),
                "is_answerable": is_answerable,
                "expected_doc_id": question_rec.get("doc_id"),
                "expected_page": question_rec.get("page_number"),
                "status": "ok",
                "abstained": abstained,
                "did_generate": did_generate,
                "citations": citations,
                "verification": ver_report,
                "retrieval": {
                    "final_chunk_ids": extracted_final["chunk_ids"],
                    "final_doc_ids": extracted_final["doc_ids"],
                    "final_pages": extracted_final["pages"],
                    "final_scores": extracted_final["scores"],
                    "pool_chunk_ids": extracted_pool["chunk_ids"],
                    "accepted_chunk_ids": [p["chunk_id"] for p in accepted_passages],
                },
                "agent": {
                    "retry_count": int(final_state.get("retry_count", 0)),
                    "retrieval_attempts": len(final_state.get("query_history") or []),
                    "query_history": list(final_state.get("query_history") or []),
                    "evidence_grade": final_state.get("evidence_grade"),
                    "grade_reason": final_state.get("grade_reason", ""),
                },
                "answer_quality": answer_quality,
                "llm_judge": llm_judge,
                "total_latency_ms": total_ms,
                "stage_latencies_ms": dict(final_state.get("node_latencies_ms") or {}),
                "gemini_calls": dict(call_manager.counts),
            }
        except Exception as exc:
            total_ms = max(0.0, (self._timer() - t_start) * 1000.0)
            return {
                "question_id": qid,
                "question_type": question_rec.get("question_type"),
                "is_answerable": is_answerable,
                "expected_doc_id": question_rec.get("doc_id"),
                "expected_page": question_rec.get("page_number"),
                "status": "error",
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "call_errors": list(call_manager.errors),
                },
                "total_latency_ms": total_ms,
                "stage_latencies_ms": {},
                "gemini_calls": dict(call_manager.counts),
            }

    def run(
        self,
        db_session: Session,
        *,
        run_name: str = DEFAULT_AGENT_EVAL_RUN_NAME,
        top_k: int = DEFAULT_AGENT_EVAL_TOP_K,
        candidate_k: int = DEFAULT_AGENT_EVAL_CANDIDATE_K,
        max_retries: int = DEFAULT_MAX_RETRIES,
        limit: int | None = None,
        question_ids: Sequence[str] | None = None,
        skip_judge: bool = True,
        warmup_query: str = DEFAULT_AGENT_EVAL_WARMUP_QUERY,
        cache_path: Path | None = None,
        persist_to_db: bool = True,
    ) -> dict[str, Any]:
        """Run paired No-Agent vs. Agent comparison over benchmark questions."""
        resolved_top_k = _validate_positive_int(top_k, "top_k")
        resolved_candidate_k = _validate_positive_int(candidate_k, "candidate_k")
        if limit is not None:
            _validate_positive_int(limit, "limit")

        if not self.benchmark_path.exists():
            raise AgentEvaluationError(f"Benchmark file not found: {self.benchmark_path}")
        if not self.qrels_path.exists():
            raise AgentEvaluationError(f"Qrels file not found: {self.qrels_path}")

        raw_benchmark = self.benchmark_path.read_bytes()
        raw_qrels = self.qrels_path.read_bytes()
        benchmark_sha256 = compute_sha256_bytes(raw_benchmark)
        qrels_sha256 = compute_sha256_bytes(raw_qrels)

        try:
            benchmark = json.loads(raw_benchmark.decode("utf-8"))
            qrels_data = load_qrels(self.qrels_path)
            if qrels_data.get("reviewed") is not True:
                raise AgentEvaluationError(
                    "benchmark_qrels.json must have reviewed=true before running Phase 7 evaluation."
                )
            qrels_map = validate_qrels(
                qrels_data,
                db_session=db_session,
                benchmark_path=self.benchmark_path,
            )
            doc_count = int(db_session.execute(select(func.count(Document.id))).scalar_one())
            chunk_count = int(
                db_session.execute(select(func.count(DocumentChunk.chunk_id))).scalar_one()
            )
        except (json.JSONDecodeError, QrelsError, SQLAlchemyError) as exc:
            raise AgentEvaluationError(f"Pre-flight validation failed: {exc}") from exc

        all_questions = list(benchmark.get("questions", []))
        if question_ids:
            wanted = {qid.strip() for qid in question_ids if qid.strip()}
            selected_questions = [q for q in all_questions if q["question_id"] in wanted]
        else:
            selected_questions = all_questions

        if limit is not None:
            selected_questions = selected_questions[:limit]

        if not selected_questions:
            raise AgentEvaluationError("No benchmark questions matched selection criteria.")

        answerable_count = sum(1 for q in selected_questions if q.get("is_answerable") is True)
        unanswerable_count = sum(1 for q in selected_questions if q.get("is_answerable") is False)
        selected_rel_count = sum(
            len(qrels_map[q["question_id"]])
            for q in selected_questions
            if q.get("is_answerable") is True
        )

        # Warm up hybrid_rerank retrieval outside steady-state query timings.
        t_w0 = self._timer()
        self.dispatcher.retrieve_unrestricted_for_benchmark(
            method=RetrievalMethod.HYBRID_RERANK.value,
            question=warmup_query,
            db_session=db_session,
            top_k=resolved_top_k,
            candidate_k=resolved_candidate_k,
            doc_id=None,
            trusted_benchmark=True,
        )
        warmup_ms = max(0.0, (self._timer() - t_w0) * 1000.0)

        cache_data: dict[str, dict[str, Any]] = {"no_agent": {}, "agent": {}}
        if cache_path is not None and cache_path.exists():
            try:
                loaded_cache = json.loads(cache_path.read_text(encoding="utf-8"))
                for pname in ("no_agent", "agent"):
                    if isinstance(loaded_cache.get(pname), dict):
                        cache_data[pname] = loaded_cache[pname]
            except json.JSONDecodeError:
                pass

        gemini_model = getattr(self.llm, "model_name", "custom_llm")
        score_threshold = getattr(self.grader, "score_threshold", None)
        config_block = {
            "retrieval_method": RetrievalMethod.HYBRID_RERANK.value,
            "top_k": resolved_top_k,
            "candidate_k": resolved_candidate_k,
            "max_retries": max_retries,
            "gemini_model": gemini_model,
            "score_threshold": score_threshold,
            "skip_judge": bool(skip_judge),
            "doc_id_filter": None,
            "question_limit": limit,
        }

        eval_run: EvaluationRun | None = None
        if persist_to_db:
            try:
                eval_run = EvaluationRun(
                    run_name=run_name,
                    status="running",
                    metrics={
                        "schema_version": "1.0.0",
                        "phase": "phase7_agent_vs_baseline",
                        "config": config_block,
                        "benchmark_sha256": benchmark_sha256,
                        "qrels_sha256": qrels_sha256,
                    },
                )
                db_session.add(eval_run)
                db_session.commit()
            except SQLAlchemyError as exc:
                db_session.rollback()
                raise AgentEvaluationError(
                    f"Failed to persist evaluation_runs start row: {exc}"
                ) from exc

        call_manager = _GeminiCallManager(
            delay_seconds=self.delay_seconds,
            max_rate_limit_retries=self.max_rate_limit_retries,
            backoff_base_seconds=self.backoff_base_seconds,
            max_backoff_seconds=self.max_backoff_seconds,
            sleep_fn=self._sleep_fn,
            jitter_fn=self._jitter_fn,
        )

        def _flush_cache() -> None:
            if cache_path is None:
                return
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")

        try:
            no_agent_records: list[dict[str, Any]] = []
            agent_records: list[dict[str, Any]] = []

            for q_rec in selected_questions:
                qid = q_rec["question_id"]

                cached_na = cache_data["no_agent"].get(qid)
                if isinstance(cached_na, dict) and cached_na.get("status") == "ok":
                    no_agent_records.append(cached_na)
                else:
                    rec_na = self._evaluate_no_agent_question(
                        q_rec,
                        db_session=db_session,
                        top_k=resolved_top_k,
                        candidate_k=resolved_candidate_k,
                        call_manager=call_manager,
                        skip_judge=skip_judge,
                    )
                    no_agent_records.append(rec_na)
                    if rec_na.get("status") == "ok":
                        cache_data["no_agent"][qid] = rec_na
                        _flush_cache()

                cached_ag = cache_data["agent"].get(qid)
                if isinstance(cached_ag, dict) and cached_ag.get("status") == "ok":
                    agent_records.append(cached_ag)
                else:
                    rec_ag = self._evaluate_agent_question(
                        q_rec,
                        db_session=db_session,
                        top_k=resolved_top_k,
                        candidate_k=resolved_candidate_k,
                        max_retries=max_retries,
                        call_manager=call_manager,
                        skip_judge=skip_judge,
                    )
                    agent_records.append(rec_ag)
                    if rec_ag.get("status") == "ok":
                        cache_data["agent"][qid] = rec_ag
                        _flush_cache()

            no_agent_summary = _summarize_pipeline_records(
                pipeline_name="no_agent",
                records=no_agent_records,
                qrels_map=qrels_map,
                top_k=resolved_top_k,
            )
            agent_summary = _summarize_pipeline_records(
                pipeline_name="agent",
                records=agent_records,
                qrels_map=qrels_map,
                top_k=resolved_top_k,
            )
            paired_summary = _compute_paired_comparison(
                no_agent_records=no_agent_records,
                agent_records=agent_records,
                qrels_map=qrels_map,
                top_k=resolved_top_k,
            )
            total_errors = (
                int(no_agent_summary.get("error_count", 0))
                + int(agent_summary.get("error_count", 0))
            )
            final_status = "completed_with_errors" if total_errors > 0 else "completed"

            payload: dict[str, Any] = {
                "schema_version": "1.0.0",
                "phase": "phase7_agent_vs_baseline",
                "evaluation_run_id": (
                    str(eval_run.id) if isinstance(eval_run, EvaluationRun) else None
                ),
                "run_name": run_name,
                "run_status": final_status,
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
                    "total_questions": len(selected_questions),
                    "answerable": answerable_count,
                    "unanswerable": unanswerable_count,
                    "relevant_chunk_ids": selected_rel_count,
                },
                "warmup": {
                    "warmup_query": warmup_query,
                    "first_warmup_ms": warmup_ms,
                },
                "config": config_block,
                "pipelines": {
                    "no_agent": no_agent_summary,
                    "agent": agent_summary,
                },
                "paired_comparison": paired_summary,
            }

            if persist_to_db and eval_run is not None:
                eval_run.status = final_status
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
                            "phase": "phase7_agent_vs_baseline",
                            "run_name": run_name,
                            "config": config_block,
                            "error": {"type": type(exc).__name__, "message": str(exc)},
                        }
                        db_session.commit()
                except SQLAlchemyError:
                    db_session.rollback()
            raise AgentEvaluationError(f"Agent evaluation failed: {exc}") from exc
