"""Validate RetrieveIQ's Phase 1 benchmark corpus and PDF citations."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator
from pypdf import PdfReader

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BACKEND_DIR / "data"
PAPERS_DIR = DATA_DIR / "papers"
BENCHMARK_PATH = DATA_DIR / "benchmark.json"
SCHEMA_PATH = DATA_DIR / "benchmark.schema.json"

LIGATURE_REPLACEMENTS = (
    ("\ufb00", "ff"),
    ("\ufb01", "fi"),
    ("\ufb02", "fl"),
    ("\ufb03", "ffi"),
    ("\ufb04", "ffl"),
    ("/f_f", "ff"),
    ("/f_i", "fi"),
    ("/f_l", "fl"),
    ("/f_t", "ft"),
    ("/t_t", "tt"),
    ("/T_", "T"),
    ("/Q_", "Q"),
)


def normalize_text(text: str) -> str:
    """Normalize ligatures, PDF extraction artifacts, and whitespace for matching."""
    normalized = text
    for src, dst in LIGATURE_REPLACEMENTS:
        normalized = normalized.replace(src, dst)
    collapsed = re.sub(r"\s+", " ", normalized).strip()
    return re.sub(r"-\s*", "", collapsed)


def load_json(path: Path) -> dict:
    """Load and parse a UTF-8 JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_benchmark() -> int:
    """Run schema, structural, PDF, and evidence verification checks."""
    errors: list[str] = []

    if not BENCHMARK_PATH.exists():
        print(f"ERROR: Missing benchmark file: {BENCHMARK_PATH}")
        return 1
    if not SCHEMA_PATH.exists():
        print(f"ERROR: Missing schema file: {SCHEMA_PATH}")
        return 1

    try:
        benchmark = load_json(BENCHMARK_PATH)
    except json.JSONDecodeError as exc:
        print(f"ERROR: Invalid JSON in {BENCHMARK_PATH}: {exc}")
        return 1

    schema = load_json(SCHEMA_PATH)
    validator = Draft202012Validator(schema)
    for err in sorted(validator.iter_errors(benchmark), key=lambda e: list(e.path)):
        path_str = ".".join(str(p) for p in err.path) or "<root>"
        errors.append(f"Schema error at '{path_str}': {err.message}")

    documents = benchmark.get("documents", [])
    questions = benchmark.get("questions", [])

    doc_map: dict[str, dict] = {}
    pdf_pages: dict[str, list[str]] = {}

    for doc in documents:
        doc_id = doc.get("doc_id", "")
        if doc_id in doc_map:
            errors.append(f"Duplicate doc_id in documents: '{doc_id}'")
            continue
        doc_map[doc_id] = doc

        pdf_path = PAPERS_DIR / doc.get("filename", "")
        if not pdf_path.exists():
            errors.append(f"Missing PDF for '{doc_id}': {pdf_path}")
            continue

        try:
            reader = PdfReader(str(pdf_path))
        except Exception as exc:
            errors.append(f"Failed to read PDF '{pdf_path.name}': {exc}")
            continue

        actual_pages = len(reader.pages)
        declared_pages = doc.get("page_count")
        if declared_pages != actual_pages:
            errors.append(
                f"Page count mismatch for '{doc_id}': declared {declared_pages}, actual {actual_pages}"
            )

        pdf_pages[doc_id] = [normalize_text(page.extract_text() or "") for page in reader.pages]

    seen_qids: set[str] = set()
    answerable_count = 0
    unanswerable_count = 0
    doc_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()

    for q in questions:
        qid = q.get("question_id", "<missing>")
        if qid in seen_qids:
            errors.append(f"Duplicate question_id: '{qid}'")
        seen_qids.add(qid)

        q_type = q.get("question_type", "unknown")
        type_counts[q_type] += 1

        is_answerable = q.get("is_answerable")
        if is_answerable is True:
            answerable_count += 1
            for field in ("question", "expected_answer", "doc_id", "supporting_evidence"):
                val = q.get(field)
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"Question '{qid}' missing or empty '{field}'")

            doc_id = q.get("doc_id")
            if doc_id not in doc_map:
                errors.append(f"Question '{qid}' references unknown doc_id '{doc_id}'")
                continue

            doc_counts[doc_id] += 1
            page_num = q.get("page_number")
            pages = pdf_pages.get(doc_id, [])
            if not isinstance(page_num, int) or page_num < 1 or page_num > len(pages):
                errors.append(
                    f"Question '{qid}' has invalid page_number {page_num} for '{doc_id}' (1..{len(pages)})"
                )
                continue

            evidence = normalize_text(q.get("supporting_evidence", ""))
            page_text = pages[page_num - 1]
            if evidence and evidence not in page_text:
                errors.append(
                    f"Question '{qid}' supporting_evidence not found on {doc_id} page {page_num}"
                )

        elif is_answerable is False:
            unanswerable_count += 1
            for forbidden in ("doc_id", "page_number", "expected_answer", "supporting_evidence"):
                if forbidden in q and q[forbidden] is not None:
                    errors.append(
                        f"Unanswerable question '{qid}' must not specify '{forbidden}'"
                    )
            reason = q.get("unanswerable_reason")
            if not isinstance(reason, str) or not reason.strip():
                errors.append(f"Unanswerable question '{qid}' missing 'unanswerable_reason'")
        else:
            errors.append(f"Question '{qid}' has invalid is_answerable value: {is_answerable!r}")

    for doc_id in doc_map:
        if doc_counts[doc_id] == 0:
            errors.append(f"Document '{doc_id}' has 0 benchmark questions")

    if not (40 <= answerable_count <= 50):
        errors.append(f"Expected 40-50 answerable questions, found {answerable_count}")
    if not (5 <= unanswerable_count <= 10):
        errors.append(f"Expected 5-10 unanswerable questions, found {unanswerable_count}")

    print("=== RetrieveIQ Benchmark Validation Summary ===")
    print(f"Documents: {len(doc_map)}")
    print(f"Total questions: {len(questions)} (answerable={answerable_count}, unanswerable={unanswerable_count})")
    print(f"Question types: {dict(sorted(type_counts.items()))}")
    print("Distribution by document:")
    for doc_id in doc_map:
        print(f"  - {doc_id}: {doc_counts[doc_id]}")

    if errors:
        print(f"\nFAILED with {len(errors)} error(s):")
        for err in errors:
            print(f"  [!] {err}")
        return 1

    print("\nPASSED: All schema, PDF, page-number, and verbatim evidence checks succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(validate_benchmark())
