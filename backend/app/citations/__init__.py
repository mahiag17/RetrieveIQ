"""Strict citation provenance verification for RetrieveIQ."""

from app.citations.verifier import (
    DEFAULT_ABSTENTION_ANSWER,
    CitationVerificationError,
    CitationVerifier,
    StructuredCitationVerificationResult,
    VerificationResult,
    normalize_source_excerpt,
)

__all__ = [
    "CitationVerificationError",
    "CitationVerifier",
    "DEFAULT_ABSTENTION_ANSWER",
    "StructuredCitationVerificationResult",
    "VerificationResult",
    "normalize_source_excerpt",
]
