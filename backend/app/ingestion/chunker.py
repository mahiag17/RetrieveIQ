"""Page-preserving, deterministic text chunker for RetrieveIQ."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import TypedDict

from app.ingestion.cleaner import clean_page_text
from app.ingestion.pdf_loader import PageContent

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 75

_ABBREVIATION_SUFFIX_RE = re.compile(
    r"(?:\b(?:e\.g|i\.e|et\s+al|fig|eq|sec|tab|vs|dr|prof|mr|mrs|ms|no|vol|pp|approx|resp|etc))$",
    re.IGNORECASE,
)


class ChunkContent(TypedDict):
    """Chunked text payload bound to a single source document page."""

    chunk_id: str
    doc_id: str
    page: int
    text: str


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate character-based chunking configuration."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ValueError(
            f"chunk_size must be an integer (characters), got {type(chunk_size).__name__}."
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be greater than 0, got {chunk_size}.")

    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise ValueError(
            f"chunk_overlap must be an integer (characters), got {type(chunk_overlap).__name__}."
        )
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be >= 0, got {chunk_overlap}.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})."
        )


def _validate_page_entry(entry: PageContent, index: int) -> tuple[str, int, str]:
    """Validate a single page dictionary and return (doc_id, page, text)."""
    if not isinstance(entry, dict):
        raise ValueError(f"Page entry at index {index} must be a dictionary.")

    doc_id = entry.get("doc_id")
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError(f"Page entry at index {index} has invalid doc_id: {doc_id!r}.")

    page = entry.get("page")
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError(
            f"Page entry at index {index} must have a 1-based integer page, got {page!r}."
        )

    text = entry.get("text")
    if text is None:
        text = ""
    elif not isinstance(text, str):
        raise ValueError(
            f"Page entry at index {index} text must be str or None, got {type(text).__name__}."
        )

    return doc_id.strip(), page, text


def _find_paragraph_split(text: str, min_pos: int, max_pos: int) -> int | None:
    """Find the rightmost paragraph boundary (\n\n) in [min_pos, max_pos]."""
    pos = text.rfind("\n\n", min_pos, max_pos)
    if pos != -1 and pos >= min_pos:
        return pos
    return None


def _find_newline_split(text: str, min_pos: int, max_pos: int) -> int | None:
    """Find the rightmost single newline boundary in [min_pos, max_pos]."""
    pos = text.rfind("\n", min_pos, max_pos)
    if pos != -1 and pos >= min_pos:
        return pos
    return None


def _find_sentence_split(text: str, min_pos: int, max_pos: int) -> int | None:
    """Find the rightmost sentence-ending boundary in [min_pos, max_pos]."""
    search_end = min(max_pos, len(text) - 1)
    for idx in range(search_end, min_pos - 1, -1):
        ch = text[idx]
        if ch not in ".!?":
            continue
        end_idx = idx + 1
        while end_idx < len(text) and text[end_idx] in "\"')]":
            end_idx += 1
        if end_idx > max_pos or end_idx >= len(text):
            continue
        if not text[end_idx].isspace():
            continue
        if ch == "." and _ABBREVIATION_SUFFIX_RE.search(text[: idx + 1]):
            continue
        return end_idx
    return None


def _find_whitespace_split(text: str, min_pos: int, max_pos: int) -> int | None:
    """Find the rightmost whitespace boundary in [min_pos, max_pos]."""
    for idx in range(max_pos, min_pos - 1, -1):
        if idx < len(text) and text[idx].isspace():
            return idx
    return None


def _choose_split_end(text: str, start: int, chunk_size: int, chunk_overlap: int) -> int:
    """Select an end offset <= start + chunk_size preferring structural boundaries."""
    text_len = len(text)
    target_end = min(start + chunk_size, text_len)
    if target_end >= text_len:
        return text_len

    # Ensure every non-final chunk advances strictly past chunk_overlap.
    min_offset = min(chunk_size, max(chunk_overlap + 1, chunk_size // 2))
    min_pos = start + min_offset

    for finder in (_find_paragraph_split, _find_sentence_split, _find_newline_split):
        split_at = finder(text, min_pos, target_end)
        if split_at is not None and split_at > start:
            return split_at

    ws_split = _find_whitespace_split(text, min_pos, target_end)
    if ws_split is not None and ws_split > start:
        return ws_split

    # Retry whitespace across the wider safe range before resorting to a hard cut.
    wider_ws = _find_whitespace_split(text, start + chunk_overlap + 1, target_end)
    if wider_ws is not None and wider_ws > start:
        return wider_ws

    return target_end


def _choose_next_start(text: str, start: int, end: int, chunk_overlap: int) -> int:
    """Compute the next chunk start offset preserving overlap on word boundaries."""
    text_len = len(text)
    if chunk_overlap == 0:
        next_pos = end
        while next_pos < text_len and text[next_pos].isspace():
            next_pos += 1
        return next_pos

    raw_next = max(start + 1, end - chunk_overlap)

    # Align forward to the start of a word inside [raw_next, end) when possible.
    pos = raw_next
    if pos > 0 and not text[pos].isspace() and not text[pos - 1].isspace():
        while pos < end and not text[pos].isspace():
            pos += 1

    while pos < end and text[pos].isspace():
        pos += 1

    if pos < end:
        return pos

    # Fallback if a single unbroken token spans [raw_next, end): step back to word start.
    back = raw_next
    while back > start + 1 and not text[back - 1].isspace():
        back -= 1
    if back > start and not text[back].isspace():
        return back

    return raw_next


def _split_page_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split cleaned single-page text into ordered, overlapping character chunks."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = _choose_split_end(text, start, chunk_size, chunk_overlap)
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(chunk_text)

        if end >= text_len:
            break

        next_start = _choose_next_start(text, start, end, chunk_overlap)
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return chunks


def generate_chunk_id(
    doc_id: str,
    page: int,
    chunk_index: int,
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Generate a deterministic, collision-resistant identifier for a page chunk."""
    canonical = (
        f"{doc_id}\0{page}\0{chunk_index}\0{chunk_size}\0{chunk_overlap}\0{text}"
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"{doc_id}_p{page:04d}_c{chunk_index:04d}_{digest}"


def chunk_pages(
    pages: Sequence[PageContent],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    *,
    clean: bool = True,
) -> list[ChunkContent]:
    """Split PDF pages into overlapping, character-bounded chunks per page.

    Uses a boundary-aware character-based splitter (measured in Unicode
    characters, not tokens) that prefers paragraph, sentence, newline, and word
    boundaries while strictly isolating each chunk to a single source page.

    Args:
        pages: Sequence of page dictionaries with ``doc_id``, 1-based ``page``,
            and ``text`` fields (compatible with ``load_pdf`` output).
        chunk_size: Maximum chunk length in characters. Defaults to ``500``.
        chunk_overlap: Target overlap in characters between consecutive chunks on
            the same page. Must be ``>= 0`` and ``< chunk_size``. Defaults to ``75``.
        clean: Whether to apply ``clean_page_text()`` to each page before
            splitting. Set to ``False`` if the caller already cleaned pages via
            ``clean_document_pages()``.

    Returns:
        Ordered list of chunk dictionaries with keys ``chunk_id``, ``doc_id``,
        ``page``, and ``text``.

    Raises:
        ValueError: If ``chunk_size``, ``chunk_overlap``, or any page entry is invalid.
    """
    _validate_chunk_params(chunk_size, chunk_overlap)

    chunks: list[ChunkContent] = []
    for idx, entry in enumerate(pages):
        doc_id, page_num, raw_text = _validate_page_entry(entry, idx)
        prepared_text = clean_page_text(raw_text) if clean else raw_text.strip()
        if not prepared_text:
            continue

        page_chunks = _split_page_text(prepared_text, chunk_size, chunk_overlap)
        for chunk_index, chunk_text in enumerate(page_chunks):
            chunk_id = generate_chunk_id(
                doc_id=doc_id,
                page=page_num,
                chunk_index=chunk_index,
                text=chunk_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "page": page_num,
                    "text": chunk_text,
                }
            )

    return chunks
