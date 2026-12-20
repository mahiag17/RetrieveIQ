"""Conservative text cleaning utilities for extracted PDF pages."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from app.ingestion.pdf_loader import PageContent

_SOFT_HYPHEN_RE = re.compile(r"\u00ad[ \t]*\n?[ \t]*")
_BROKEN_HYPHEN_RE = re.compile(r"([A-Za-z])-[ \t]*\n[ \t]*(?=[a-z])")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\f\v]+")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^(?:(?:page|p\.?)\s*)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?$|^-\s*\d{1,4}\s*-$",
    re.IGNORECASE,
)
_DIGITS_RE = re.compile(r"\d+")
_PAGE_NUMBER_SIGNATURE = "__PAGE_NUMBER__"


def clean_page_text(text: str | None) -> str:
    """Clean extracted text from a single PDF page without altering meaning.

    Preserves mathematical symbols, numbers, technical terms, and meaningful
    punctuation while normalizing whitespace, collapsing excessive blank lines,
    and repairing words split by line-break hyphenation.

    Args:
        text: Raw text extracted from a page, or ``None``.

    Returns:
        Cleaned page text, or ``""`` if the input is ``None`` or empty.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        raise TypeError(f"text must be str or None, got {type(text).__name__}")
    if not text.strip():
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    normalized = _SOFT_HYPHEN_RE.sub("", normalized)
    normalized = _BROKEN_HYPHEN_RE.sub(r"\1", normalized)

    cleaned_lines = [
        _HORIZONTAL_SPACE_RE.sub(" ", line).strip()
        for line in normalized.split("\n")
    ]
    rejoined = "\n".join(cleaned_lines)
    rejoined = _EXCESS_NEWLINES_RE.sub("\n\n", rejoined)
    return rejoined.strip()


def _edge_signature(line: str, *, max_length: int = 100) -> str | None:
    """Return a normalized signature for an edge line candidate, or None."""
    stripped = line.strip()
    if not stripped or len(stripped) > max_length:
        return None
    if _STANDALONE_PAGE_NUM_RE.match(stripped):
        return _PAGE_NUMBER_SIGNATURE
    return _DIGITS_RE.sub("#", stripped).lower()


def _candidate_indices(lines: list[str], *, from_top: bool, edge_lines: int) -> list[int]:
    """Select conservative edge-line indices without over-reaching into short pages."""
    if not lines:
        return []
    limit = edge_lines if len(lines) >= 4 else 1
    limit = min(limit, len(lines))
    if from_top:
        return list(range(limit))
    return list(range(len(lines) - 1, len(lines) - limit - 1, -1))


def detect_repeated_headers_footers(
    pages: Sequence[PageContent],
    *,
    min_pages: int = 3,
    min_occurrence_ratio: float = 0.6,
    edge_lines: int = 2,
    max_line_length: int = 100,
) -> tuple[set[str], set[str]]:
    """Detect repeated header and footer signatures across a document's pages.

    This check is intentionally conservative: a candidate edge line is flagged
    only when it appears in the edge region of at least ``min_pages`` pages and
    at least ``min_occurrence_ratio`` of total pages in the document.

    Args:
        pages: Sequence of page dictionaries belonging to a single document.
        min_pages: Minimum number of pages required to treat a pattern as repeated.
        min_occurrence_ratio: Minimum fraction of pages on which the edge line must appear.
        edge_lines: Maximum number of non-empty top/bottom lines to inspect per page.
        max_line_length: Maximum character length for a line to qualify as header/footer.

    Returns:
        Tuple of ``(header_signatures, footer_signatures)``.
    """
    if len(pages) < min_pages or edge_lines < 1:
        return set(), set()

    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()

    for page in pages:
        cleaned = clean_page_text(page.get("text"))
        lines = [line for line in cleaned.split("\n") if line.strip()]
        if not lines:
            continue

        top_sigs = {
            sig
            for idx in _candidate_indices(lines, from_top=True, edge_lines=edge_lines)
            if (sig := _edge_signature(lines[idx], max_length=max_line_length)) is not None
        }
        bottom_sigs = {
            sig
            for idx in _candidate_indices(lines, from_top=False, edge_lines=edge_lines)
            if (sig := _edge_signature(lines[idx], max_length=max_line_length)) is not None
        }

        for sig in top_sigs:
            top_counts[sig] += 1
        for sig in bottom_sigs:
            bottom_counts[sig] += 1

    threshold = max(min_pages, math.ceil(len(pages) * min_occurrence_ratio))
    header_sigs = {sig for sig, count in top_counts.items() if count >= threshold}
    footer_sigs = {sig for sig, count in bottom_counts.items() if count >= threshold}
    return header_sigs, footer_sigs


def _strip_page_edges(
    cleaned_text: str,
    header_sigs: set[str],
    footer_sigs: set[str],
    *,
    edge_lines: int = 2,
    max_line_length: int = 100,
) -> str:
    """Remove confirmed repeated header/footer lines from page edges only."""
    if not cleaned_text or (not header_sigs and not footer_sigs):
        return cleaned_text

    lines = cleaned_text.split("\n")
    non_empty_indices = [i for i, line in enumerate(lines) if line.strip()]
    if not non_empty_indices:
        return ""

    limit = edge_lines if len(non_empty_indices) >= 4 else 1
    to_remove: set[int] = set()

    if header_sigs:
        for idx in non_empty_indices[:limit]:
            sig = _edge_signature(lines[idx], max_length=max_line_length)
            if sig in header_sigs:
                to_remove.add(idx)
            else:
                break

    if footer_sigs:
        for idx in reversed(non_empty_indices[-limit:]):
            if idx in to_remove:
                continue
            sig = _edge_signature(lines[idx], max_length=max_line_length)
            if sig in footer_sigs:
                to_remove.add(idx)
            else:
                break

    if not to_remove:
        return cleaned_text

    remaining = [line for idx, line in enumerate(lines) if idx not in to_remove]
    return clean_page_text("\n".join(remaining))


def clean_document_pages(
    pages: Sequence[PageContent],
    *,
    remove_headers_footers: bool = True,
    min_pages: int = 3,
    min_occurrence_ratio: float = 0.6,
    edge_lines: int = 2,
) -> list[PageContent]:
    """Clean all pages of a document while preserving page boundaries and metadata.

    Args:
        pages: Sequence of ``PageContent`` items from a single document.
        remove_headers_footers: Whether to conservatively strip repeated headers/footers.
        min_pages: Minimum pages required for repeated header/footer detection.
        min_occurrence_ratio: Minimum fraction of pages required for detection.
        edge_lines: Number of edge lines inspected per page when detecting headers/footers.

    Returns:
        A new list of ``PageContent`` dictionaries with cleaned ``text`` fields.

    Raises:
        ValueError: If ``pages`` mixes multiple distinct ``doc_id`` values.
    """
    if not pages:
        return []

    doc_ids = {page["doc_id"] for page in pages}
    if len(doc_ids) > 1:
        raise ValueError(
            f"clean_document_pages expects pages from a single document, got {sorted(doc_ids)}"
        )

    header_sigs: set[str] = set()
    footer_sigs: set[str] = set()
    if remove_headers_footers:
        header_sigs, footer_sigs = detect_repeated_headers_footers(
            pages,
            min_pages=min_pages,
            min_occurrence_ratio=min_occurrence_ratio,
            edge_lines=edge_lines,
        )

    cleaned_pages: list[PageContent] = []
    for page in pages:
        cleaned = clean_page_text(page.get("text"))
        if remove_headers_footers and (header_sigs or footer_sigs):
            cleaned = _strip_page_edges(
                cleaned,
                header_sigs,
                footer_sigs,
                edge_lines=edge_lines,
            )
        cleaned_pages.append(
            {
                "doc_id": page["doc_id"],
                "page": page["page"],
                "text": cleaned,
            }
        )

    return cleaned_pages
