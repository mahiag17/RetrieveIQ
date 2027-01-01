"""Strict provenance-checking citation verifier built atop llm.citations."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.analysis.claims import ExtractedClaim
from app.analysis.contradictions import (
    ALLOWED_COMPARISON_OUTCOMES,
    ALLOWED_CONFIDENCE_LEVELS,
    ALLOWED_CONTRADICTION_CATEGORIES,
    MAX_CONTRADICTION_FINDINGS,
    ContradictionFinding,
)
from app.llm.citations import VerifiedCitation, validate_and_map_citations
from app.retrieval.dense import RetrievedPassage

DEFAULT_ABSTENTION_ANSWER = (
    "Insufficient verified evidence: the retrieved research-paper passages do not "
    "contain enough evidence to answer this question reliably."
)

_BRACKET_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_WHITESPACE_RE = re.compile(r"\s+")
_FINDING_ALLOWED_FIELDS = frozenset(ContradictionFinding.model_fields.keys())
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


class StructuredCitationVerificationResult(BaseModel):
    """Strict provenance-verification result for structured contradiction findings."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    provenance_valid: bool = True
    verified_finding_count: int = Field(default=0, ge=0)
    rejected_finding_count: int = Field(default=0, ge=0)
    rejection_reasons: list[str] = Field(default_factory=list, max_length=200)
    verified_findings: list[ContradictionFinding] = Field(
        default_factory=list,
        max_length=MAX_CONTRADICTION_FINDINGS,
    )
    semantic_faithfulness_checked: bool = False
    diagnostics: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_invariants(self) -> "StructuredCitationVerificationResult":
        if self.verified_finding_count != len(self.verified_findings):
            raise ValueError(
                "verified_finding_count must match len(verified_findings)."
            )
        if (
            self.rejected_finding_count > 0 or len(self.rejection_reasons) > 0
        ) and self.is_valid:
            raise ValueError(
                "is_valid cannot be True when rejected_finding_count > 0 or "
                "rejection_reasons is non-empty."
            )
        if not self.provenance_valid and self.is_valid:
            raise ValueError(
                "is_valid cannot be True when provenance_valid is False."
            )
        return self


def normalize_source_excerpt(text: str) -> str:
    """Collapse repeated whitespace (spaces, tabs, line breaks) without altering text."""
    if not isinstance(text, str):
        raise CitationVerificationError("source_excerpt must be a string.")
    return _WHITESPACE_RE.sub(" ", text).strip()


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

    def verify_contradictions(
        self,
        findings: Sequence[ContradictionFinding | Mapping[str, Any]],
        trusted_claims: (
            Sequence[ExtractedClaim | Mapping[str, Any]]
            | Mapping[str, ExtractedClaim | Mapping[str, Any]]
        ),
    ) -> StructuredCitationVerificationResult:
        """Verify structured contradiction findings against trusted ExtractedClaim provenance.

        This verification confirms structural integrity, cross-document/cross-chunk rules,
        finding ID uniqueness, and exact/whitespace-normalized provenance alignment only;
        it does NOT prove semantic entailment or semantic faithfulness.
        """
        if isinstance(findings, (str, bytes, Mapping)) or not isinstance(findings, Sequence):
            raise CitationVerificationError("findings must be a sequence.")

        trusted_by_id = _index_trusted_claims(trusted_claims)

        verified_findings: list[ContradictionFinding] = []
        rejection_reasons: list[str] = []
        provenance_errors: list[str] = []
        structural_errors: list[str] = []
        seen_finding_ids: set[str] = set()
        rejected_count = 0

        for idx, raw_finding in enumerate(findings):
            if isinstance(raw_finding, ContradictionFinding):
                payload = raw_finding.model_dump()
            elif isinstance(raw_finding, Mapping):
                payload = dict(raw_finding)
            else:
                reason = (
                    f"finding[{idx}]: expected ContradictionFinding or mapping, "
                    f"got {type(raw_finding).__name__}."
                )
                rejection_reasons.append(reason)
                structural_errors.append(reason)
                rejected_count += 1
                continue

            struct_err = _validate_structured_finding_fields(
                payload,
                idx=idx,
                seen_finding_ids=seen_finding_ids,
            )
            if struct_err is not None:
                rejection_reasons.append(struct_err)
                structural_errors.append(struct_err)
                rejected_count += 1
                continue

            trusted_a, err_a = _verify_finding_side(
                payload,
                side="a",
                trusted_by_id=trusted_by_id,
                idx=idx,
            )
            if err_a is not None or trusted_a is None:
                reason = err_a or f"finding[{idx}]: side A provenance check failed."
                rejection_reasons.append(reason)
                provenance_errors.append(reason)
                rejected_count += 1
                continue

            trusted_b, err_b = _verify_finding_side(
                payload,
                side="b",
                trusted_by_id=trusted_by_id,
                idx=idx,
            )
            if err_b is not None or trusted_b is None:
                reason = err_b or f"finding[{idx}]: side B provenance check failed."
                rejection_reasons.append(reason)
                provenance_errors.append(reason)
                rejected_count += 1
                continue

            if trusted_a.doc_id == trusted_b.doc_id:
                reason = (
                    f"finding[{idx}]: trusted claims share identical doc_id "
                    f"{trusted_a.doc_id!r}."
                )
                rejection_reasons.append(reason)
                provenance_errors.append(reason)
                rejected_count += 1
                continue

            if trusted_a.chunk_id == trusted_b.chunk_id:
                reason = (
                    f"finding[{idx}]: trusted claims share identical chunk_id "
                    f"{trusted_a.chunk_id!r}."
                )
                rejection_reasons.append(reason)
                provenance_errors.append(reason)
                rejected_count += 1
                continue

            # Preserve authoritative trusted excerpts verbatim in the verified result.
            authoritative_payload = {
                **payload,
                "source_excerpt_a": trusted_a.source_excerpt,
                "source_excerpt_b": trusted_b.source_excerpt,
            }
            try:
                verified_model = ContradictionFinding.model_validate(authoritative_payload)
            except (ValidationError, TypeError, ValueError) as exc:
                reason = (
                    f"finding[{idx}]: failed ContradictionFinding schema validation "
                    f"({type(exc).__name__})."
                )
                rejection_reasons.append(reason)
                structural_errors.append(reason)
                rejected_count += 1
                continue

            if len(verified_findings) >= MAX_CONTRADICTION_FINDINGS:
                reason = (
                    f"finding[{idx}]: exceeded MAX_CONTRADICTION_FINDINGS "
                    f"({MAX_CONTRADICTION_FINDINGS})."
                )
                rejection_reasons.append(reason)
                structural_errors.append(reason)
                rejected_count += 1
                continue

            verified_findings.append(verified_model)

        provenance_valid = len(provenance_errors) == 0
        is_valid = rejected_count == 0
        diagnostics: dict[str, Any] = {
            "input_finding_count": len(findings),
            "trusted_claim_count": len(trusted_by_id),
            "provenance_errors": provenance_errors[:200],
            "structural_errors": structural_errors[:200],
            "note": (
                "Structured citation verification checks claim existence, "
                "cross-document/cross-chunk rules, schema consistency, and "
                "whitespace-normalized excerpt alignment only; it does not "
                "prove semantic entailment or semantic faithfulness."
            ),
        }

        return StructuredCitationVerificationResult(
            is_valid=is_valid,
            provenance_valid=provenance_valid,
            verified_finding_count=len(verified_findings),
            rejected_finding_count=rejected_count,
            rejection_reasons=rejection_reasons[:200],
            verified_findings=verified_findings,
            semantic_faithfulness_checked=False,
            diagnostics=diagnostics,
        )


def _index_trusted_claims(
    trusted_claims: (
        Sequence[ExtractedClaim | Mapping[str, Any]]
        | Mapping[str, ExtractedClaim | Mapping[str, Any]]
    ),
) -> dict[str, ExtractedClaim]:
    """Validate and index authoritative ExtractedClaim records by claim_id."""
    if isinstance(trusted_claims, (str, bytes)) or not isinstance(
        trusted_claims, (Sequence, Mapping)
    ):
        raise CitationVerificationError(
            "trusted_claims must be a sequence or mapping of ExtractedClaim."
        )

    indexed: dict[str, ExtractedClaim] = {}
    items = (
        trusted_claims.items()
        if isinstance(trusted_claims, Mapping)
        else ((None, item) for item in trusted_claims)
    )
    for map_key, raw in items:
        try:
            claim = (
                raw
                if isinstance(raw, ExtractedClaim)
                else ExtractedClaim.model_validate(raw)
            )
        except (ValidationError, TypeError, ValueError) as exc:
            raise CitationVerificationError(
                f"Invalid trusted claim record ({type(exc).__name__})."
            ) from exc

        if map_key is not None and str(map_key) != claim.claim_id:
            raise CitationVerificationError(
                f"trusted_claims key {map_key!r} mismatches claim_id {claim.claim_id!r}."
            )

        existing = indexed.get(claim.claim_id)
        if existing is not None and existing != claim:
            raise CitationVerificationError(
                f"Conflicting trusted claim records for claim_id {claim.claim_id!r}."
            )
        indexed[claim.claim_id] = claim

    return indexed


def _validate_structured_finding_fields(
    payload: Mapping[str, Any],
    *,
    idx: int,
    seen_finding_ids: set[str],
) -> str | None:
    """Validate finding-level schema rules, duplicate IDs, and outcome/category consistency."""
    extra_keys = set(payload.keys()) - _FINDING_ALLOWED_FIELDS
    if extra_keys:
        return f"finding[{idx}]: unexpected fields {sorted(extra_keys)!r}."

    finding_id = payload.get("finding_id")
    if not isinstance(finding_id, str) or not finding_id.strip() or len(finding_id) > 256:
        return f"finding[{idx}]: invalid or missing finding_id {finding_id!r}."
    if finding_id in seen_finding_ids:
        return f"finding[{idx}]: duplicate finding_id {finding_id!r}."
    seen_finding_ids.add(finding_id)

    outcome = payload.get("outcome")
    if not isinstance(outcome, str) or outcome not in ALLOWED_COMPARISON_OUTCOMES:
        return f"finding[{idx}]: unsupported outcome {outcome!r}."

    category = payload.get("category")
    if category is not None and (
        not isinstance(category, str) or category not in ALLOWED_CONTRADICTION_CATEGORIES
    ):
        return f"finding[{idx}]: unsupported category {category!r}."

    if outcome == "contradiction" and category is None:
        return f"finding[{idx}]: outcome='contradiction' requires a valid category."
    if outcome != "contradiction" and category is not None:
        return f"finding[{idx}]: category must be null when outcome={outcome!r}."

    confidence = payload.get("confidence")
    if not isinstance(confidence, str) or confidence not in ALLOWED_CONFIDENCE_LEVELS:
        return f"finding[{idx}]: unsupported confidence {confidence!r}."

    explanation = payload.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        return f"finding[{idx}]: explanation must be a non-empty string."

    setting_differences = payload.get("setting_differences")
    if setting_differences is not None and not isinstance(setting_differences, str):
        return f"finding[{idx}]: setting_differences must be a string or null."

    uncertainty_reason = payload.get("uncertainty_reason")
    if uncertainty_reason is not None and not isinstance(uncertainty_reason, str):
        return f"finding[{idx}]: uncertainty_reason must be a string or null."
    if outcome == "uncertain" and (not uncertainty_reason or not uncertainty_reason.strip()):
        return f"finding[{idx}]: outcome='uncertain' requires a non-empty uncertainty_reason."

    if payload.get("claim_a_id") == payload.get("claim_b_id"):
        return f"finding[{idx}]: cannot compare a claim with itself."
    if payload.get("doc_a_id") == payload.get("doc_b_id"):
        return f"finding[{idx}]: both sides refer to the same document."
    if payload.get("chunk_a_id") == payload.get("chunk_b_id"):
        return f"finding[{idx}]: both sides refer to the same chunk."

    return None


def _verify_finding_side(
    payload: Mapping[str, Any],
    *,
    side: str,
    trusted_by_id: Mapping[str, ExtractedClaim],
    idx: int,
) -> tuple[ExtractedClaim | None, str | None]:
    """Verify side A or side B provenance fields strictly against trusted claims."""
    claim_id_key = f"claim_{side}_id"
    doc_id_key = f"doc_{side}_id"
    doc_title_key = f"doc_{side}_title"
    chunk_id_key = f"chunk_{side}_id"
    page_key = f"page_{side}"
    claim_text_key = f"claim_{side}_text"
    excerpt_key = f"source_excerpt_{side}"
    span_key = f"evidence_span_{side}"
    side_label = f"side {side.upper()}"

    claim_id = payload.get(claim_id_key)
    if not isinstance(claim_id, str) or not claim_id.strip():
        return None, f"finding[{idx}]: {side_label} missing valid {claim_id_key}."

    trusted = trusted_by_id.get(claim_id)
    if trusted is None:
        return None, (
            f"finding[{idx}]: {side_label} references missing trusted claim {claim_id!r}."
        )

    doc_id = payload.get(doc_id_key)
    if doc_id != trusted.doc_id:
        return None, (
            f"finding[{idx}]: {side_label} {doc_id_key} {doc_id!r} mismatches "
            f"trusted claim doc_id {trusted.doc_id!r}."
        )

    doc_title = payload.get(doc_title_key)
    if doc_title != trusted.document_title:
        return None, (
            f"finding[{idx}]: {side_label} {doc_title_key} {doc_title!r} mismatches "
            f"trusted claim document_title {trusted.document_title!r}."
        )

    chunk_id = payload.get(chunk_id_key)
    if chunk_id != trusted.chunk_id:
        return None, (
            f"finding[{idx}]: {side_label} {chunk_id_key} {chunk_id!r} mismatches "
            f"trusted claim chunk_id {trusted.chunk_id!r}."
        )

    page = payload.get(page_key)
    if isinstance(page, bool) or not isinstance(page, int) or page < 1 or page != trusted.page:
        return None, (
            f"finding[{idx}]: {side_label} {page_key} {page!r} mismatches "
            f"trusted claim page {trusted.page!r}."
        )

    claim_text = payload.get(claim_text_key)
    if claim_text != trusted.claim_text:
        return None, (
            f"finding[{idx}]: {side_label} {claim_text_key} mismatches trusted claim_text."
        )

    excerpt = payload.get(excerpt_key)
    if not isinstance(excerpt, str) or not excerpt.strip():
        return None, (
            f"finding[{idx}]: {side_label} {excerpt_key} is missing or empty."
        )
    if normalize_source_excerpt(excerpt) != normalize_source_excerpt(trusted.source_excerpt):
        return None, (
            f"finding[{idx}]: {side_label} {excerpt_key} mismatches trusted source_excerpt."
        )

    evidence_span = payload.get(span_key)
    if evidence_span is not None and not isinstance(evidence_span, str):
        return None, (
            f"finding[{idx}]: {side_label} {span_key} must be a string or null."
        )
    if evidence_span != trusted.evidence_span:
        return None, (
            f"finding[{idx}]: {side_label} {span_key} mismatches trusted evidence_span."
        )

    return trusted, None
