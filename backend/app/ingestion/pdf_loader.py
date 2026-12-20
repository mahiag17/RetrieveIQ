"""Page-by-page PDF text extraction using PyMuPDF."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import pymupdf


class PageContent(TypedDict):
    """Extracted text payload for a single PDF page."""

    doc_id: str
    page: int
    text: str


class PDFLoadError(ValueError):
    """Raised when a PDF cannot be opened, parsed, or yields no content."""


def _validate_inputs(pdf_path: str | Path, doc_id: str) -> Path:
    """Validate document ID and PDF file path before opening."""
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string.")

    if not isinstance(pdf_path, (str, Path)) or not str(pdf_path).strip():
        raise ValueError("pdf_path must be a non-empty path.")

    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if not path.is_file():
        raise PDFLoadError(f"PDF path is not a regular file: {path}")
    if path.stat().st_size == 0:
        raise PDFLoadError(f"PDF file is empty (0 bytes): {path}")

    return path


def load_pdf(pdf_path: str | Path, doc_id: str) -> list[PageContent]:
    """Extract text page by page from a PDF file using PyMuPDF.

    Args:
        pdf_path: Path to the input PDF file.
        doc_id: Stable document identifier associated with the PDF.

    Returns:
        A list of dictionaries (one per page) containing:
        - ``doc_id``: document identifier
        - ``page``: 1-based physical PDF page number
        - ``text``: extracted text for that page

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
        ValueError: If ``doc_id`` or ``pdf_path`` is empty/invalid.
        PDFLoadError: If the PDF is unreadable, corrupt, encrypted, has zero
            pages, or contains no extractable text.
    """
    path = _validate_inputs(pdf_path, doc_id)
    normalized_doc_id = doc_id.strip()

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise PDFLoadError(f"Failed to open PDF '{path}': {exc}") from exc

    pages: list[PageContent] = []
    with doc:
        if doc.needs_pass:
            raise PDFLoadError(f"PDF is encrypted and requires a password: {path}")

        if doc.page_count == 0:
            raise PDFLoadError(f"PDF contains no pages: {path}")

        for page_num in range(1, doc.page_count + 1):
            try:
                page = doc.load_page(page_num - 1)
                text = page.get_text("text")
            except Exception as exc:
                raise PDFLoadError(
                    f"Failed to extract text from page {page_num} of '{path}': {exc}"
                ) from exc

            pages.append(
                {
                    "doc_id": normalized_doc_id,
                    "page": page_num,
                    "text": text,
                }
            )

    if all(not entry["text"].strip() for entry in pages):
        raise PDFLoadError(f"PDF contains no extractable text: {path}")

    return pages
