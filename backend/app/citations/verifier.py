"""Strict provenance-checking citation verifier built atop llm.citations."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

from app.llm.citations import VerifiedCitation, validate_and_map_citations
from app.retrieval.dense import RetrievedPassage

DEFAULT_ABSTENTION_ANSWER = (
    "Insufficient verified evidence: the retrieved research-paper passages do not "
    "contain enough evidence to answer this question reliably."
)

_BRACKET_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_ABSTENTION_PHRASES = (
    "do not contain sufficient information",
    "does not contain sufficient information",
    "not contain enough evidence",
    "insufficient verified evidence",
    "insufficient information",
    "cannot answer this question from the supplied passages",
)


class CitationVerificationError(RuntimeError):
    """Raised when citation verification encounters invalid configuration or types."""


class VerificationResult(TypedDict):
    """Structured result emitted by ``CitationVerifier.verify``."""

    verified_answer: str
    citations: list[VerifiedCitation]
    is_valid: bool
    provenance_valid: bool
    removed_invalid_citations: list[int]
    uncited_answer_flagged: bool
    abstained_by_verifier: bool
    semantic_faithfulness_checked: bool
    diagnostics: dict[str, Any]


def _extract_raw_citation_numbers(answer: str) -> list[int]:
    """Extract all integer bracket references (including 0 and out-of-range)."""
    numbers: list[int] = []
    for match in _BRACKET_CITATION_RE.finditer(answer):
        for part in match.group(1).split(","):
            numbers.append(int(part.strip()))
    return numbers


def _is_abstention_text(text: str) -> bool:
    lowered = text.strip().lower()
    if not lowered:
        return True
    return any(phrase in lowered for phrase in _ABSTENTION_PHRASES)


class CitationVerifier:
    """Verify answer citations against supplied passages and current retrieval pool."""

    def __init__(
        self,
        *,
        abstention_answer: str = DEFAULT_ABSTENTION_ANSWER,
        fail_on_uncited: bool = True,
        fail_on_removed_invalid: bool = False,
    ) -> None:
        if not isinstance(abstention_answer, str) or not abstention_answer.strip():
            raise ValueError("abstention_answer must be a non-empty string.")
        self.abstention_answer = abstention_answer.strip()
        self.fail_on_uncited = bool(fail_on_uncited)
        self.fail_on_removed_invalid = bool(fail_on_removed_invalid)

    def _abstain_result(
        self,
        *,
        provenance_valid: bool,
        removed_invalid_citations: list[int],
        uncited_answer_flagged: bool,
        abstained_by_verifier: bool,
        diagnostics: dict[str, Any],
    ) -> VerificationResult:
        return {
            "verified_answer": self.abstention_answer,
            "citations": [],
            "is_valid": False,
            "provenance_valid": provenance_valid,
            "removed_invalid_citations": removed_invalid_citations,
            "uncited_answer_flagged": uncited_answer_flagged,
            "abstained_by_verifier": abstained_by_verifier,
            "semantic_faithfulness_checked": False,
            "diagnostics": diagnostics,
        }

    def verify(
        self,
        answer: str,
        supplied_passages: Sequence[RetrievedPassage],
        retrieved_chunk_pool: Mapping[str, RetrievedPassage],
        *,
        provided_citations: Sequence[VerifiedCitation | Mapping[str, Any]] | None = None,
    ) -> VerificationResult:
        """Verify answer citations strictly against supplied passages and retrieval pool.

        Citation validity here confirms mapping, numbering, and retrieved provenance
        only; it is NOT proof of semantic faithfulness.
        """
        if not isinstance(answer, str):
            raise CitationVerificationError("answer must be a string.")
        if not isinstance(retrieved_chunk_pool, Mapping):
            raise CitationVerificationError("retrieved_chunk_pool must be a mapping.")

        raw_numbers = _extract_raw_citation_numbers(answer)
        cleaned_answer, mapped_citations = validate_and_map_citations(
            answer, supplied_passages
        )

        removed_invalid: list[int] = []
        seen_removed: set[int] = set()
        max_idx = len(supplied_passages)
        for num in raw_numbers:
            if not (1 <= num <= max_idx) and num not in seen_removed:
                seen_removed.add(num)
                removed_invalid.append(num)

        citations_to_check: Sequence[Mapping[str, Any]] = (
            provided_citations if provided_citations is not None else mapped_citations
        )

        provenance_errors: list[str] = []
        verified_citations: list[VerifiedCitation] = []
        seen_citation_nums: set[int] = set()

        for item in citations_to_check:
            cit_num = item.get("citation_number")
            if isinstance(cit_num, bool) or not isinstance(cit_num, int) or not (1 <= cit_num <= max_idx):
                provenance_errors.append(
                    f"Citation number {cit_num!r} is out of range for {max_idx} supplied passages."
                )
                continue

            if cit_num in seen_citation_nums:
                continue

            chunk_id = item.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                provenance_errors.append(f"Citation [{cit_num}] has invalid chunk_id: {chunk_id!r}.")
                continue
            normalized_cid = chunk_id.strip()

            expected_supplied = supplied_passages[cit_num - 1]
            if expected_supplied["chunk_id"] != normalized_cid:
                provenance_errors.append(
                    f"Citation [{cit_num}] chunk_id {normalized_cid!r} does not match "
                    f"supplied passage [{cit_num}] ({expected_supplied['chunk_id']!r})."
                )
                continue

            pool_record = retrieved_chunk_pool.get(normalized_cid)
            if pool_record is None:
                provenance_errors.append(
                    f"Citation [{cit_num}] chunk_id {normalized_cid!r} was not retrieved in retrieved_chunk_pool."
                )
                continue

            doc_id = item.get("doc_id")
            document_title = item.get("document_title")
            page = item.get("page")

            if doc_id != pool_record["doc_id"]:
                provenance_errors.append(
                    f"Citation [{cit_num}] doc_id {doc_id!r} mismatches retrieved chunk ({pool_record['doc_id']!r})."
                )
                continue

            if document_title != pool_record["document_title"]:
                provenance_errors.append(
                    f"Citation [{cit_num}] document_title {document_title!r} mismatches "
                    f"retrieved chunk ({pool_record['document_title']!r})."
                )
                continue

            if isinstance(page, bool) or not isinstance(page, int) or page < 1 or int(page) != int(pool_record["page"]):
                provenance_errors.append(
                    f"Citation [{cit_num}] page {page!r} mismatches retrieved chunk ({pool_record['page']!r})."
                )
                continue

            seen_citation_nums.add(cit_num)
            verified_citations.append(
                {
                    "citation_number": cit_num,
                    "doc_id": pool_record["doc_id"],
                    "document_title": pool_record["document_title"],
                    "page": int(pool_record["page"]),
                    "chunk_id": normalized_cid,
                }
            )

        provenance_valid = len(provenance_errors) == 0
        llm_abstained = _is_abstention_text(cleaned_answer)
        uncited_flagged = (not llm_abstained) and (len(verified_citations) == 0)

        diagnostics: dict[str, Any] = {
            "raw_citation_numbers": raw_numbers,
            "supplied_passage_count": len(supplied_passages),
            "pool_size": len(retrieved_chunk_pool),
            "provenance_errors": provenance_errors,
            "llm_abstained": llm_abstained,
            "note": (
                "Citation provenance validity verifies retrieved chunk existence and "
                "metadata alignment only; it does not prove semantic faithfulness."
            ),
        }

        if llm_abstained and not provenance_errors and not removed_invalid:
            return {
                "verified_answer": cleaned_answer or self.abstention_answer,
                "citations": [],
                "is_valid": True,
                "provenance_valid": True,
                "removed_invalid_citations": [],
                "uncited_answer_flagged": False,
                "abstained_by_verifier": False,
                "semantic_faithfulness_checked": False,
                "diagnostics": diagnostics,
            }

        if not provenance_valid:
            return self._abstain_result(
                provenance_valid=False,
                removed_invalid_citations=removed_invalid,
                uncited_answer_flagged=uncited_flagged,
                abstained_by_verifier=True,
                diagnostics=diagnostics,
            )

        if uncited_flagged and self.fail_on_uncited:
            return self._abstain_result(
                provenance_valid=True,
                removed_invalid_citations=removed_invalid,
                uncited_answer_flagged=True,
                abstained_by_verifier=True,
                diagnostics=diagnostics,
            )

        if removed_invalid and self.fail_on_removed_invalid:
            return self._abstain_result(
                provenance_valid=True,
                removed_invalid_citations=removed_invalid,
                uncited_answer_flagged=uncited_flagged,
                abstained_by_verifier=True,
                diagnostics=diagnostics,
            )

        return {
            "verified_answer": cleaned_answer,
            "citations": verified_citations,
            "is_valid": not uncited_flagged,
            "provenance_valid": True,
            "removed_invalid_citations": removed_invalid,
            "uncited_answer_flagged": uncited_flagged,
            "abstained_by_verifier": False,
            "semantic_faithfulness_checked": False,
            "diagnostics": diagnostics,
        }
