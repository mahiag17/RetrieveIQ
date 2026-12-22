"""Citation validation and mapping between inline [N] markers and retrieved passages."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TypedDict

from app.retrieval.dense import RetrievedPassage

# Matches bracketed numeric references such as [1], [2], or [1, 2].
_BRACKET_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class VerifiedCitation(TypedDict):
    """Structured citation mapped back to PostgreSQL chunk provenance."""

    citation_number: int
    doc_id: str
    document_title: str
    page: int
    chunk_id: str


def validate_and_map_citations(
    answer: str,
    passages: Sequence[RetrievedPassage],
) -> tuple[str, list[VerifiedCitation]]:
    """Validate inline citations against ``passages`` and return structured metadata.

    Any fabricated or out-of-range citation numbers (e.g. ``[0]`` or ``[99]`` when
    only 5 passages were supplied) are stripped from the returned answer text and
    excluded from the structured citations list.
    """
    if not isinstance(answer, str):
        raise ValueError("answer must be a string.")

    max_index = len(passages)
    seen_numbers: set[int] = set()
    ordered_numbers: list[int] = []

    def _replace_match(match: re.Match[str]) -> str:
        raw_nums = [int(part.strip()) for part in match.group(1).split(",")]
        valid_nums = [num for num in raw_nums if 1 <= num <= max_index]
        if not valid_nums:
            return ""
        for num in valid_nums:
            if num not in seen_numbers:
                seen_numbers.add(num)
                ordered_numbers.append(num)
        return "".join(f"[{num}]" for num in valid_nums)

    cleaned_answer = _BRACKET_CITATION_RE.sub(_replace_match, answer)
    cleaned_answer = re.sub(r" {2,}", " ", cleaned_answer)
    cleaned_answer = re.sub(r" ([.,;:!?])", r"\1", cleaned_answer).strip()

    citations: list[VerifiedCitation] = []
    for num in ordered_numbers:
        passage = passages[num - 1]
        citations.append(
            {
                "citation_number": num,
                "doc_id": passage["doc_id"],
                "document_title": passage["document_title"],
                "page": passage["page"],
                "chunk_id": passage["chunk_id"],
            }
        )

    return cleaned_answer, citations
