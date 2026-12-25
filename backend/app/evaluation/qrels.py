"""Chunk-level relevance judgment (qrels) generation and PostgreSQL validation."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import DocumentChunk

BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK_PATH = BACKEND_DIR / "data" / "benchmark.json"
DEFAULT_QRELS_PATH = BACKEND_DIR / "data" / "benchmark_qrels.json"

DEFAULT_EV_COV_THRESHOLD = 0.35
DEFAULT_CHUNK_COV_THRESHOLD = 0.45
DEFAULT_PRIMARY_EV_COV_THRESHOLD = 0.85

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class QrelsError(RuntimeError):
    """Raised when loading, generating, or validating chunk-level qrels fails."""


def tokenize_for_qrels(text: str) -> list[str]:
    """Extract lowercase ASCII alphanumeric tokens for evidence-to-chunk matching."""
    if not isinstance(text, str):
        raise ValueError(f"Expected string text, got {type(text).__name__}.")
    return _TOKEN_RE.findall(text.lower())


def extract_token_bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    """Build ordered token bigram set (with 1-token fallback if length == 1)."""
    if not tokens:
        return set()
    if len(tokens) == 1:
        return {(tokens[0], "")}
    return set(zip(tokens, tokens[1:]))


def compute_sha256_bytes(raw: bytes) -> str:
    """Return hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(raw).hexdigest()


def score_chunk_against_evidence(
    evidence_bigrams: set[tuple[str, str]],
    chunk_text: str,
) -> dict[str, Any]:
    """Compute bidirectional token-bigram overlap metrics for one candidate chunk."""
    chunk_tokens = tokenize_for_qrels(chunk_text)
    chunk_bigrams = extract_token_bigrams(chunk_tokens)

    if not evidence_bigrams or not chunk_bigrams:
        return {
            "evidence_coverage": 0.0,
            "chunk_coverage": 0.0,
            "matched_bigram_count": 0,
            "evidence_bigram_count": len(evidence_bigrams),
            "chunk_bigram_count": len(chunk_bigrams),
            "matched_bigrams": set(),
        }

    matched = evidence_bigrams & chunk_bigrams
    return {
        "evidence_coverage": len(matched) / len(evidence_bigrams),
        "chunk_coverage": len(matched) / len(chunk_bigrams),
        "matched_bigram_count": len(matched),
        "evidence_bigram_count": len(evidence_bigrams),
        "chunk_bigram_count": len(chunk_bigrams),
        "matched_bigrams": matched,
    }


def select_relevant_chunks_for_question(
    question_record: dict[str, Any],
    page_chunks: list[dict[str, Any]],
    *,
    ev_cov_threshold: float = DEFAULT_EV_COV_THRESHOLD,
    chunk_cov_threshold: float = DEFAULT_CHUNK_COV_THRESHOLD,
    primary_ev_cov_threshold: float = DEFAULT_PRIMARY_EV_COV_THRESHOLD,
) -> dict[str, Any]:
    """Match a single answerable benchmark question to page chunks with overlap-tail pruning."""
    qid = question_record.get("question_id")
    doc_id = question_record.get("doc_id")
    page_number = question_record.get("page_number")
    evidence = question_record.get("supporting_evidence", "")

    if not page_chunks:
        raise QrelsError(
            f"Question '{qid}' has 0 candidate chunks in PostgreSQL for ({doc_id}, page {page_number})."
        )

    evidence_tokens = tokenize_for_qrels(evidence)
    evidence_bigrams = extract_token_bigrams(evidence_tokens)
    if not evidence_bigrams:
        raise QrelsError(f"Question '{qid}' supporting_evidence produced 0 tokens.")

    scored: list[dict[str, Any]] = []
    for chunk in sorted(page_chunks, key=lambda c: c["chunk_id"]):
        stats = score_chunk_against_evidence(evidence_bigrams, chunk["text"])
        meets_threshold = (
            stats["evidence_coverage"] >= ev_cov_threshold
            or stats["chunk_coverage"] >= chunk_cov_threshold
        )
        scored.append(
            {
                "chunk_id": chunk["chunk_id"],
                "char_length": len(chunk["text"]),
                "evidence_coverage": round(stats["evidence_coverage"], 4),
                "chunk_coverage": round(stats["chunk_coverage"], 4),
                "matched_bigram_count": stats["matched_bigram_count"],
                "evidence_bigram_count": stats["evidence_bigram_count"],
                "chunk_bigram_count": stats["chunk_bigram_count"],
                "meets_threshold": meets_threshold,
                "selected": meets_threshold,
                "excluded_reason": None,
                "_matched_bigrams": stats["matched_bigrams"],
            }
        )

    # Identify primary chunk(s) that already capture nearly all evidence.
    primary_candidates = [
        item
        for item in scored
        if item["selected"] and item["evidence_coverage"] >= primary_ev_cov_threshold
    ]

    overlap_tail_excluded: list[str] = []
    if primary_candidates:
        primary_union: set[tuple[str, str]] = set()
        for p in primary_candidates:
            primary_union |= p["_matched_bigrams"]

        for item in scored:
            if not item["selected"] or item in primary_candidates:
                continue
            item_matched: set[tuple[str, str]] = item["_matched_bigrams"]
            if not item_matched:
                continue
            uncovered_by_primary = len(item_matched - primary_union)
            contained_ratio = len(item_matched & primary_union) / len(item_matched)
            # Exclude tail chunks whose matched bigrams come solely/almost solely
            # from the chunk overlap window already captured by a primary chunk.
            if uncovered_by_primary <= 2 or contained_ratio >= 0.90:
                item["selected"] = False
                item["excluded_reason"] = (
                    f"overlap_tail (uncovered_bigrams={uncovered_by_primary}, "
                    f"contained_in_primary={contained_ratio:.2f})"
                )
                overlap_tail_excluded.append(item["chunk_id"])

    selected_ids = [item["chunk_id"] for item in scored if item["selected"]]
    fallback_used = False
    if not selected_ids:
        best_item = max(
            scored,
            key=lambda item: (item["evidence_coverage"], item["chunk_coverage"], item["chunk_id"]),
        )
        best_item["selected"] = True
        best_item["excluded_reason"] = None
        selected_ids = [best_item["chunk_id"]]
        fallback_used = True

    candidate_records = []
    for item in scored:
        if item["matched_bigram_count"] == 0 and not item["selected"]:
            continue
        clean_item = {k: v for k, v in item.items() if k != "_matched_bigrams"}
        candidate_records.append(clean_item)

    return {
        "question_id": qid,
        "question_type": question_record.get("question_type"),
        "doc_id": doc_id,
        "page_number": page_number,
        "evidence_char_length": len(evidence),
        "evidence_bigram_count": len(evidence_bigrams),
        "relevant_chunk_ids": selected_ids,
        "overlap_tail_excluded": overlap_tail_excluded,
        "fallback_top_match_used": fallback_used,
        "page_chunk_count": len(scored),
        "candidates": candidate_records,
    }


def generate_qrels(
    db_session: Session,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    *,
    ev_cov_threshold: float = DEFAULT_EV_COV_THRESHOLD,
    chunk_cov_threshold: float = DEFAULT_CHUNK_COV_THRESHOLD,
    primary_ev_cov_threshold: float = DEFAULT_PRIMARY_EV_COV_THRESHOLD,
) -> dict[str, Any]:
    """Generate and DB-validate chunk-level qrels for all answerable benchmark questions."""
    if not benchmark_path.exists():
        raise QrelsError(f"Benchmark file not found: {benchmark_path}")

    raw_benchmark = benchmark_path.read_bytes()
    benchmark = json.loads(raw_benchmark.decode("utf-8"))
    benchmark_sha256 = compute_sha256_bytes(raw_benchmark)

    try:
        rows = db_session.execute(
            select(
                DocumentChunk.chunk_id,
                DocumentChunk.doc_id,
                DocumentChunk.page,
                DocumentChunk.text,
            ).order_by(DocumentChunk.doc_id, DocumentChunk.page, DocumentChunk.chunk_id)
        ).all()
    except SQLAlchemyError as exc:
        raise QrelsError(f"Failed to query PostgreSQL document_chunks: {exc}") from exc

    if not rows:
        raise QrelsError("PostgreSQL document_chunks table is empty; cannot generate qrels.")

    chunks_by_doc_page: dict[tuple[str, int], list[dict[str, Any]]] = {}
    all_chunk_meta: dict[str, tuple[str, int]] = {}
    for row in rows:
        chunks_by_doc_page.setdefault((row.doc_id, int(row.page)), []).append(
            {
                "chunk_id": row.chunk_id,
                "doc_id": row.doc_id,
                "page": int(row.page),
                "text": row.text,
            }
        )
        all_chunk_meta[row.chunk_id] = (row.doc_id, int(row.page))

    entries: list[dict[str, Any]] = []
    answerable_questions = [
        q for q in benchmark.get("questions", []) if q.get("is_answerable") is True
    ]
    unanswerable_ids = [
        q.get("question_id")
        for q in benchmark.get("questions", [])
        if q.get("is_answerable") is False
    ]

    for question_record in answerable_questions:
        doc_id = question_record["doc_id"]
        page_num = int(question_record["page_number"])
        page_chunks = chunks_by_doc_page.get((doc_id, page_num), [])
        entry = select_relevant_chunks_for_question(
            question_record,
            page_chunks,
            ev_cov_threshold=ev_cov_threshold,
            chunk_cov_threshold=chunk_cov_threshold,
            primary_ev_cov_threshold=primary_ev_cov_threshold,
        )
        for cid in entry["relevant_chunk_ids"]:
            if cid not in all_chunk_meta:
                raise QrelsError(f"Selected chunk_id '{cid}' missing in PostgreSQL.")
        entries.append(entry)

    payload = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_version": benchmark.get("version"),
        "benchmark_sha256": benchmark_sha256,
        "validation_status": "db_verified_pending_manual_review",
        "reviewed": False,
        "matching_rule": {
            "strategy": "bidirectional_token_bigram_overlap",
            "token_regex": r"[a-z0-9]+",
            "candidate_scope": "same_doc_id_and_page_number",
            "ev_cov_threshold": ev_cov_threshold,
            "chunk_cov_threshold": chunk_cov_threshold,
            "overlap_tail_protection": {
                "enabled": True,
                "primary_ev_cov_threshold": primary_ev_cov_threshold,
                "max_uncovered_bigrams": 2,
                "min_contained_ratio": 0.90,
            },
        },
        "summary": {
            "answerable_questions": len(entries),
            "unanswerable_questions_excluded": len(unanswerable_ids),
            "total_selected_chunks": sum(len(e["relevant_chunk_ids"]) for e in entries),
            "single_chunk_questions": sum(1 for e in entries if len(e["relevant_chunk_ids"]) == 1),
            "multi_chunk_questions": sum(1 for e in entries if len(e["relevant_chunk_ids"]) > 1),
            "overlap_tail_pruned_questions": sum(
                1 for e in entries if len(e["overlap_tail_excluded"]) > 0
            ),
            "fallback_questions": sum(1 for e in entries if e["fallback_top_match_used"]),
        },
        "qrels": entries,
    }
    return payload


def save_qrels(
    qrels_data: dict[str, Any],
    output_path: Path = DEFAULT_QRELS_PATH,
) -> Path:
    """Write qrels JSON payload to disk with stable readable indentation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(qrels_data, indent=2, ensure_ascii=False) + "\n"
    output_path.write_text(serialized, encoding="utf-8")
    return output_path


def load_qrels(qrels_path: Path = DEFAULT_QRELS_PATH) -> dict[str, Any]:
    """Load qrels JSON payload from disk."""
    if not qrels_path.exists():
        raise QrelsError(f"Qrels file not found: {qrels_path}")
    try:
        return json.loads(qrels_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise QrelsError(f"Invalid JSON in qrels file {qrels_path}: {exc}") from exc


def validate_qrels(
    qrels_data: dict[str, Any],
    db_session: Session | None = None,
    *,
    benchmark_path: Path | None = None,
) -> dict[str, Any]:
    """Validate structure, answerable coverage, and PostgreSQL existence of selected chunks."""
    if not isinstance(qrels_data, dict):
        raise QrelsError("qrels_data must be a JSON object.")

    entries = qrels_data.get("qrels")
    if not isinstance(entries, list) or not entries:
        raise QrelsError("qrels_data['qrels'] must be a non-empty list.")

    seen_qids: set[str] = set()
    all_selected_ids: set[str] = set()
    qrels_by_qid: dict[str, list[str]] = {}

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise QrelsError(f"qrels[{idx}] must be a dictionary.")
        qid = entry.get("question_id")
        if not isinstance(qid, str) or not qid.strip():
            raise QrelsError(f"qrels[{idx}] has invalid question_id: {qid!r}.")
        if qid in seen_qids:
            raise QrelsError(f"Duplicate question_id in qrels: '{qid}'.")
        seen_qids.add(qid)

        rel_ids = entry.get("relevant_chunk_ids")
        if not isinstance(rel_ids, list) or not rel_ids:
            raise QrelsError(f"Question '{qid}' must have a non-empty relevant_chunk_ids list.")

        cleaned_ids: list[str] = []
        for cid in rel_ids:
            if not isinstance(cid, str) or not cid.strip():
                raise QrelsError(f"Question '{qid}' has invalid chunk_id: {cid!r}.")
            cleaned_ids.append(cid.strip())
            all_selected_ids.add(cid.strip())
        qrels_by_qid[qid] = cleaned_ids

    if benchmark_path is not None:
        benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
        expected_answerable = {
            q["question_id"]
            for q in benchmark.get("questions", [])
            if q.get("is_answerable") is True
        }
        expected_unanswerable = {
            q["question_id"]
            for q in benchmark.get("questions", [])
            if q.get("is_answerable") is False
        }
        missing = sorted(expected_answerable - seen_qids)
        extra_unans = sorted(expected_unanswerable & seen_qids)
        if missing:
            raise QrelsError(f"Qrels missing answerable question(s): {missing}")
        if extra_unans:
            raise QrelsError(f"Qrels must exclude unanswerable question(s): {extra_unans}")

    if db_session is not None:
        try:
            db_rows = db_session.execute(
                select(DocumentChunk.chunk_id, DocumentChunk.doc_id, DocumentChunk.page).where(
                    DocumentChunk.chunk_id.in_(sorted(all_selected_ids))
                )
            ).all()
        except SQLAlchemyError as exc:
            raise QrelsError(f"PostgreSQL validation failed: {exc}") from exc

        db_map = {row.chunk_id: (row.doc_id, int(row.page)) for row in db_rows}
        missing_chunks = sorted(all_selected_ids - set(db_map.keys()))
        if missing_chunks:
            raise QrelsError(
                f"Selected relevant chunk_id(s) not found in PostgreSQL: {missing_chunks[:10]}"
            )
        for entry in entries:
            qid = entry["question_id"]
            doc_id = entry.get("doc_id")
            page_num = entry.get("page_number")
            for cid in entry["relevant_chunk_ids"]:
                db_doc, db_page = db_map[cid]
                if doc_id is not None and db_doc != doc_id:
                    raise QrelsError(
                        f"Question '{qid}' chunk '{cid}' belongs to doc '{db_doc}', expected '{doc_id}'."
                    )
                if page_num is not None and db_page != int(page_num):
                    raise QrelsError(
                        f"Question '{qid}' chunk '{cid}' belongs to page {db_page}, expected {page_num}."
                    )

    return qrels_by_qid


def format_qrels_review_table(qrels_data: dict[str, Any]) -> str:
    """Format a compact review table across all questions in qrels_data."""
    lines = [
        "| QID | Type | Doc ID | Page | Selected Chunks (ev_cov / chunk_cov) | Overlap-Tail Pruned |",
        "| :--- | :--- | :--- | :---: | :--- | :--- |",
    ]
    for entry in qrels_data.get("qrels", []):
        cand_map = {c["chunk_id"]: c for c in entry.get("candidates", [])}
        selected_desc = ", ".join(
            f"{cid} ({cand_map[cid]['evidence_coverage']:.2f}/{cand_map[cid]['chunk_coverage']:.2f})"
            if cid in cand_map
            else cid
            for cid in entry["relevant_chunk_ids"]
        )
        pruned = ", ".join(entry.get("overlap_tail_excluded", [])) or "—"
        lines.append(
            f"| {entry['question_id']} | {entry.get('question_type')} | "
            f"{entry.get('doc_id')} | {entry.get('page_number')} | {selected_desc} | {pruned} |"
        )
    return "\n".join(lines)
