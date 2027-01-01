"""Offline Stage 3 tests for strict CitationVerifier and agent verify_citations node."""

from __future__ import annotations

import copy
import sys
import unittest
import uuid
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent import (  # noqa: E402
    BaseEvidenceGrader,
    BaseQueryRewriter,
    create_agent_workflow,
    create_initial_state,
)
from app.analysis import ContradictionFinding, ExtractedClaim  # noqa: E402
from app.citations import (  # noqa: E402
    DEFAULT_ABSTENTION_ANSWER,
    CitationVerificationError,
    CitationVerifier,
    StructuredCitationVerificationResult,
    normalize_source_excerpt,
)
from pydantic import ValidationError  # noqa: E402
from app.llm.base import BaseLLM  # noqa: E402
from app.retrieval.dense import RetrievedPassage  # noqa: E402


def _passage(
    cid: str,
    *,
    doc_id: str = "attention_is_all_you_need",
    document_title: str = "Attention Is All You Need",
    page: int = 3,
    text: str | None = None,
    score: float = 4.2,
) -> RetrievedPassage:
    return {
        "chunk_id": cid,
        "doc_id": doc_id,
        "document_title": document_title,
        "page": page,
        "text": text or f"Evidence text for {cid}.",
        "score": score,
    }


class TestCitationVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = CitationVerifier()
        self.p1 = _passage("att_p0003_c0001", doc_id="attention_is_all_you_need", page=3)
        self.p2 = _passage(
            "dpr_p0003_c0004",
            doc_id="dpr",
            document_title="Dense Passage Retrieval for Open-Domain Question Answering",
            page=3,
        )
        self.p_rejected = _passage(
            "bert_p0004_c0009",
            doc_id="bert",
            document_title="BERT",
            page=4,
        )
        self.pool = {
            self.p1["chunk_id"]: self.p1,
            self.p2["chunk_id"]: self.p2,
            self.p_rejected["chunk_id"]: self.p_rejected,
        }

    def test_valid_citation_with_matching_provenance_and_separate_faithfulness_flag(self) -> None:
        res = self.verifier.verify(
            "The Transformer uses N=6 encoder layers [1], while DPR uses dual encoders [2].",
            supplied_passages=[self.p1, self.p2],
            retrieved_chunk_pool=self.pool,
        )
        self.assertTrue(res["is_valid"])
        self.assertTrue(res["provenance_valid"])
        self.assertFalse(res["uncited_answer_flagged"])
        self.assertFalse(res["abstained_by_verifier"])
        self.assertFalse(res["semantic_faithfulness_checked"])
        self.assertEqual(res["removed_invalid_citations"], [])
        self.assertEqual([c["citation_number"] for c in res["citations"]], [1, 2])
        self.assertEqual(res["citations"][0]["chunk_id"], "att_p0003_c0001")
        self.assertEqual(res["citations"][0]["doc_id"], "attention_is_all_you_need")
        self.assertEqual(res["citations"][0]["page"], 3)
        self.assertEqual(res["citations"][1]["chunk_id"], "dpr_p0003_c0004")

    def test_citation_to_chunk_outside_retrieval_pool_is_rejected_and_abstains(self) -> None:
        unretrieved = _passage("hallucinated_chunk_id")
        res = self.verifier.verify(
            "Invented claim [1].",
            supplied_passages=[unretrieved],
            retrieved_chunk_pool=self.pool,
        )
        self.assertFalse(res["is_valid"])
        self.assertFalse(res["provenance_valid"])
        self.assertTrue(res["abstained_by_verifier"])
        self.assertEqual(res["citations"], [])
        self.assertEqual(res["verified_answer"], DEFAULT_ABSTENTION_ANSWER)

    def test_mismatched_doc_id_page_or_title_is_rejected_and_abstains(self) -> None:
        bad_doc = copy.deepcopy(self.p1)
        bad_doc["doc_id"] = "wrong_doc_id"
        res_doc = self.verifier.verify("Claim [1].", [bad_doc], self.pool)
        self.assertFalse(res_doc["is_valid"])
        self.assertFalse(res_doc["provenance_valid"])
        self.assertTrue(res_doc["abstained_by_verifier"])

        bad_page = copy.deepcopy(self.p1)
        bad_page["page"] = 99
        res_page = self.verifier.verify("Claim [1].", [bad_page], self.pool)
        self.assertFalse(res_page["is_valid"])
        self.assertFalse(res_page["provenance_valid"])
        self.assertTrue(res_page["abstained_by_verifier"])

        bad_title = copy.deepcopy(self.p1)
        bad_title["document_title"] = "Wrong Paper Title"
        res_title = self.verifier.verify("Claim [1].", [bad_title], self.pool)
        self.assertFalse(res_title["is_valid"])
        self.assertFalse(res_title["provenance_valid"])
        self.assertTrue(res_title["abstained_by_verifier"])

    def test_out_of_range_and_zero_citations_never_survive(self) -> None:
        # Mixed valid [1] + invalid [0] and [99]: markers stripped, [1] verified.
        res_mixed = self.verifier.verify(
            "Valid claim [1] and bogus refs [0] [99] or [0, 1].",
            supplied_passages=[self.p1],
            retrieved_chunk_pool=self.pool,
        )
        self.assertNotIn("[99]", res_mixed["verified_answer"])
        self.assertNotIn("[0]", res_mixed["verified_answer"])
        self.assertEqual(res_mixed["removed_invalid_citations"], [0, 99])
        self.assertEqual([c["citation_number"] for c in res_mixed["citations"]], [1])

        # Strict mode rejects any answer containing removed invalid citations.
        strict_verifier = CitationVerifier(fail_on_removed_invalid=True)
        res_strict = strict_verifier.verify(
            "Valid claim [1] and bogus ref [99].",
            supplied_passages=[self.p1],
            retrieved_chunk_pool=self.pool,
        )
        self.assertFalse(res_strict["is_valid"])
        self.assertTrue(res_strict["abstained_by_verifier"])
        self.assertEqual(res_strict["citations"], [])

        # Standalone [99] or [0] leaves zero citations -> abstains cleanly.
        for bad_only in ("Fabricated claim [99].", "Zero ref [0]."):
            res_only = self.verifier.verify(
                bad_only,
                supplied_passages=[self.p1],
                retrieved_chunk_pool=self.pool,
            )
            self.assertFalse(res_only["is_valid"])
            self.assertTrue(res_only["uncited_answer_flagged"])
            self.assertTrue(res_only["abstained_by_verifier"])
            self.assertEqual(res_only["verified_answer"], DEFAULT_ABSTENTION_ANSWER)

    def test_non_abstention_answer_with_no_citations_flagged_and_abstains(self) -> None:
        res = self.verifier.verify(
            "The Transformer achieved 28.4 BLEU on WMT14 English-German.",
            supplied_passages=[self.p1],
            retrieved_chunk_pool=self.pool,
        )
        self.assertFalse(res["is_valid"])
        self.assertTrue(res["uncited_answer_flagged"])
        self.assertTrue(res["abstained_by_verifier"])
        self.assertEqual(res["citations"], [])
        self.assertEqual(res["verified_answer"], DEFAULT_ABSTENTION_ANSWER)

        # Explicit abstention answer should not be flagged as an uncited claim error.
        res_abstain = self.verifier.verify(
            "The supplied passages do not contain sufficient information to answer this question.",
            supplied_passages=[self.p1],
            retrieved_chunk_pool=self.pool,
        )
        self.assertTrue(res_abstain["is_valid"])
        self.assertFalse(res_abstain["uncited_answer_flagged"])
        self.assertEqual(res_abstain["citations"], [])

    def test_duplicate_citations_deduplicated_in_original_order(self) -> None:
        res = self.verifier.verify(
            "Point A [2], point B [1], restated A [2], restated B [1, 2].",
            supplied_passages=[self.p1, self.p2],
            retrieved_chunk_pool=self.pool,
        )
        self.assertTrue(res["is_valid"])
        self.assertEqual([c["citation_number"] for c in res["citations"]], [2, 1])
        self.assertEqual(
            [c["chunk_id"] for c in res["citations"]],
            ["dpr_p0003_c0004", "att_p0003_c0001"],
        )

    def test_accepted_passage_numbering_and_rejected_chunk_cannot_be_cited(self) -> None:
        # Accepted list has [p2, p1] -> [1] must map to p2, [2] to p1; p_rejected is in pool only.
        accepted = [self.p2, self.p1]
        res_ok = self.verifier.verify(
            "First [1] and second [2].",
            supplied_passages=accepted,
            retrieved_chunk_pool=self.pool,
        )
        self.assertTrue(res_ok["is_valid"])
        self.assertEqual(res_ok["citations"][0]["chunk_id"], self.p2["chunk_id"])
        self.assertEqual(res_ok["citations"][1]["chunk_id"], self.p1["chunk_id"])

        # Trying to cite p_rejected as [3] (even though p_rejected is in retrieved_chunk_pool) fails.
        res_rejected_index = self.verifier.verify(
            "Uses rejected chunk [3].",
            supplied_passages=accepted,
            retrieved_chunk_pool=self.pool,
        )
        self.assertFalse(res_rejected_index["is_valid"])
        self.assertTrue(res_rejected_index["abstained_by_verifier"])
        self.assertEqual(res_rejected_index["removed_invalid_citations"], [3])

        # Explicitly supplied citation pointing to p_rejected at [1] fails provenance against accepted.
        res_tampered_cit = self.verifier.verify(
            "Claim [1].",
            supplied_passages=accepted,
            retrieved_chunk_pool=self.pool,
            provided_citations=[
                {
                    "citation_number": 1,
                    "doc_id": self.p_rejected["doc_id"],
                    "document_title": self.p_rejected["document_title"],
                    "page": self.p_rejected["page"],
                    "chunk_id": self.p_rejected["chunk_id"],
                }
            ],
        )
        self.assertFalse(res_tampered_cit["is_valid"])
        self.assertFalse(res_tampered_cit["provenance_valid"])
        self.assertTrue(res_tampered_cit["abstained_by_verifier"])

    def test_invalid_inputs_raise_citation_verification_error(self) -> None:
        with self.assertRaises(CitationVerificationError):
            self.verifier.verify(123, [self.p1], self.pool)  # type: ignore[arg-type]
        with self.assertRaises(CitationVerificationError):
            self.verifier.verify("Claim [1].", [self.p1], "not_a_mapping")  # type: ignore[arg-type]


class TestAgentCitationVerifierIntegration(unittest.TestCase):
    def test_agent_graph_abstains_safely_when_verifier_rejects_uncited_answer(self) -> None:
        p1 = _passage("att_p0003_c0001")
        p_rej = _passage("att_p0003_c0002", page=4)

        class _Disp:
            def retrieve(self, **_kw: Any) -> list[RetrievedPassage]:
                return [p1, p_rej]

        class _Grader(BaseEvidenceGrader):
            def grade(self, question: str, passages: Any) -> Any:
                return {
                    "grade": "sufficient",
                    "reason": "att_p0003_c0001 sufficient",
                    "relevant_chunk_ids": ["att_p0003_c0001"],
                }

        class _Rewriter(BaseQueryRewriter):
            def rewrite(self, *_args: Any) -> str:
                return "unused"

        class _UncitedLLM(BaseLLM):
            def generate_answer(self, question: str, passages: Any) -> str:
                # Cites only fabricated [99] and tries [2] (rejected chunk not in accepted_passages).
                return "Transformer uses 6 layers [2][99]."

        graph = create_agent_workflow(
            dispatcher=_Disp(),
            grader=_Grader(),
            rewriter=_Rewriter(),
            llm=_UncitedLLM(),
            verifier=CitationVerifier(),
        )

        uid = uuid.uuid4()
        final_state = graph.invoke(
            create_initial_state("How many encoder layers?", user_id=uid),
            config={"configurable": {"db_session": object(), "authenticated_user_id": str(uid)}},
        )

        self.assertTrue(final_state["abstained"])
        self.assertEqual(final_state["citations"], [])
        self.assertEqual(final_state["final_answer"], DEFAULT_ABSTENTION_ANSWER)
        self.assertFalse(final_state["verification_report"]["is_valid"])
        self.assertTrue(final_state["verification_report"]["uncited_answer_flagged"])
        self.assertTrue(final_state["verification_report"]["abstained_by_verifier"])
        self.assertEqual(
            final_state["verification_report"]["removed_invalid_citations"],
            [2, 99],
        )


def _trusted_claim(
    *,
    claim_id: str,
    doc_id: str,
    document_title: str | None = None,
    chunk_id: str | None = None,
    page: int = 2,
    claim_text: str,
    source_excerpt: str | None = None,
    evidence_span: str | None = None,
) -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=claim_id,
        doc_id=doc_id,
        document_title=document_title or f"Paper for {doc_id}",
        chunk_id=chunk_id or f"{doc_id}_p{page:04d}_c0001",
        page=page,
        claim_text=claim_text,
        topic="Benchmark performance",
        metric="EM",
        dataset="Natural Questions",
        setting="open-domain",
        reported_value=None,
        polarity="neutral",
        evidence_span=evidence_span,
        source_excerpt=source_excerpt or claim_text,
    )


def _finding_dict(
    claim_a: ExtractedClaim,
    claim_b: ExtractedClaim,
    *,
    finding_id: str = "cmp::verified_pair_1",
    outcome: str = "contradiction",
    category: str | None = "opposite_numerical",
    explanation: str = "Claim A and Claim B report conflicting EM scores.",
    setting_differences: str | None = None,
    confidence: str = "high",
    uncertainty_reason: str | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "finding_id": finding_id,
        "outcome": outcome,
        "category": category,
        "claim_a_id": claim_a.claim_id,
        "doc_a_id": claim_a.doc_id,
        "doc_a_title": claim_a.document_title,
        "chunk_a_id": claim_a.chunk_id,
        "page_a": claim_a.page,
        "claim_a_text": claim_a.claim_text,
        "source_excerpt_a": claim_a.source_excerpt,
        "evidence_span_a": claim_a.evidence_span,
        "claim_b_id": claim_b.claim_id,
        "doc_b_id": claim_b.doc_id,
        "doc_b_title": claim_b.document_title,
        "chunk_b_id": claim_b.chunk_id,
        "page_b": claim_b.page,
        "claim_b_text": claim_b.claim_text,
        "source_excerpt_b": claim_b.source_excerpt,
        "evidence_span_b": claim_b.evidence_span,
        "explanation": explanation,
        "setting_differences": setting_differences,
        "confidence": confidence,
        "uncertainty_reason": uncertainty_reason,
    }
    data.update(overrides)
    return data


class TestStructuredCitationVerification(unittest.TestCase):
    """Offline Stage 11.3B tests for structured contradiction provenance verification."""

    def setUp(self) -> None:
        self.verifier = CitationVerifier()
        self.claim_a = _trusted_claim(
            claim_id="claim_a1",
            doc_id="doc_alpha",
            document_title="Paper Alpha",
            chunk_id="alpha_p0002_c0001",
            page=2,
            claim_text="Method X achieved 88.4 EM on Natural Questions.",
            source_excerpt="We evaluate Method X.\nMethod X achieved 88.4   EM on\tNatural Questions.",
            evidence_span="Method X achieved 88.4   EM",
        )
        self.claim_b = _trusted_claim(
            claim_id="claim_b1",
            doc_id="doc_beta",
            document_title="Paper Beta",
            chunk_id="beta_p0005_c0003",
            page=5,
            claim_text="Method X scored 74.1 EM on Natural Questions.",
            source_excerpt="In our runs, Method X scored 74.1 EM on Natural Questions.",
            evidence_span="Method X scored 74.1 EM",
        )
        self.claim_c_no_span = _trusted_claim(
            claim_id="claim_c1",
            doc_id="doc_gamma",
            document_title="Paper Gamma",
            chunk_id="gamma_p0003_c0002",
            page=3,
            claim_text="Method X matches baseline recall on Natural Questions.",
            source_excerpt="Method X matches baseline recall on Natural Questions.",
            evidence_span=None,
        )
        self.trusted = [self.claim_a, self.claim_b, self.claim_c_no_span]

    def test_valid_outcomes_preserve_distinct_semantics_and_provenance(self) -> None:
        f_contra = ContradictionFinding.model_validate(
            _finding_dict(self.claim_a, self.claim_b, finding_id="cmp::contra")
        )
        f_no_contra = ContradictionFinding.model_validate(
            _finding_dict(
                self.claim_a,
                self.claim_c_no_span,
                finding_id="cmp::no_contra",
                outcome="no_contradiction",
                category=None,
                explanation="Method X recall statement aligns with EM findings.",
            )
        )
        f_uncertain = ContradictionFinding.model_validate(
            _finding_dict(
                self.claim_b,
                self.claim_c_no_span,
                finding_id="cmp::uncertain",
                outcome="uncertain",
                category=None,
                confidence="low",
                explanation="Split parameters are underspecified.",
                uncertainty_reason="Paper Gamma does not report exact split size.",
            )
        )
        f_incomp = ContradictionFinding.model_validate(
            _finding_dict(
                self.claim_a,
                self.claim_c_no_span,
                finding_id="cmp::incomp",
                outcome="incomparable",
                category=None,
                explanation="EM and recall measure distinct properties.",
                setting_differences="Metrics differ: EM vs recall.",
            )
        )
        f_insuff = ContradictionFinding.model_validate(
            _finding_dict(
                self.claim_b,
                self.claim_c_no_span,
                finding_id="cmp::insuff",
                outcome="insufficient_evidence",
                category=None,
                explanation="Insufficient shared context.",
            )
        )

        res = self.verifier.verify_contradictions(
            [f_contra, f_no_contra, f_uncertain, f_incomp, f_insuff],
            self.trusted,
        )
        self.assertIsInstance(res, StructuredCitationVerificationResult)
        self.assertTrue(res.is_valid)
        self.assertTrue(res.provenance_valid)
        self.assertFalse(res.semantic_faithfulness_checked)
        self.assertEqual(res.verified_finding_count, 5)
        self.assertEqual(res.rejected_finding_count, 0)
        self.assertEqual(res.rejection_reasons, [])
        self.assertEqual(
            [f.outcome for f in res.verified_findings],
            ["contradiction", "no_contradiction", "uncertain", "incomparable", "insufficient_evidence"],
        )

    def test_provenance_mismatches_and_missing_claims_are_rejected(self) -> None:
        mismatch_cases: list[tuple[str, dict[str, Any]]] = [
            ("missing_claim_ref", {"claim_a_id": "nonexistent_claim"}),
            ("wrong_doc_id", {"doc_a_id": "doc_tampered"}),
            ("wrong_doc_title", {"doc_b_title": "Tampered Title"}),
            ("wrong_chunk_id", {"chunk_a_id": "wrong_chunk"}),
            ("wrong_page_int", {"page_b": 99}),
            ("wrong_page_bool", {"page_a": True}),
            ("modified_claim_text", {"claim_a_text": "Method X achieved 99.9 EM on Natural Questions."}),
            ("modified_source_excerpt", {"source_excerpt_b": "In our runs, Method X scored 99.1 EM on Natural Questions."}),
            ("modified_evidence_span", {"evidence_span_a": "Method X achieved 99.9 EM"}),
            ("fabricated_evidence_span_when_none", _finding_dict(self.claim_a, self.claim_c_no_span, evidence_span_b="fabricated")),
            ("dropped_evidence_span_when_present", {"evidence_span_b": None}),
        ]

        for label, patch in mismatch_cases:
            with self.subTest(case=label):
                bad = (
                    patch
                    if "finding_id" in patch
                    else _finding_dict(self.claim_a, self.claim_b, **patch)
                )
                res = self.verifier.verify_contradictions([bad], self.trusted)
                self.assertFalse(res.is_valid)
                self.assertFalse(res.provenance_valid)
                self.assertEqual(res.verified_finding_count, 0)
                self.assertEqual(res.verified_findings, [])
                self.assertEqual(res.rejected_finding_count, 1)
                self.assertEqual(len(res.rejection_reasons), 1)

    def test_structural_invariants_same_doc_same_chunk_duplicates_and_malformed(self) -> None:
        # Same-document finding (even across different chunks)
        same_doc_claim_2 = _trusted_claim(
            claim_id="claim_a2",
            doc_id="doc_alpha",
            document_title="Paper Alpha",
            chunk_id="alpha_p0004_c0009",
            page=4,
            claim_text="Method X failed ablation check.",
        )
        # Same-chunk finding (even across forged different doc_ids)
        same_chunk_other_doc = _trusted_claim(
            claim_id="claim_same_chunk_b",
            doc_id="doc_delta",
            document_title="Paper Delta",
            chunk_id="alpha_p0002_c0001",
            page=2,
            claim_text="Method X scored lower.",
        )
        trusted_ext = [*self.trusted, same_doc_claim_2, same_chunk_other_doc]

        structural_cases: list[tuple[str, Any]] = [
            ("same_doc", _finding_dict(self.claim_a, same_doc_claim_2)),
            ("same_chunk", _finding_dict(self.claim_a, same_chunk_other_doc)),
            ("contradiction_missing_category", _finding_dict(self.claim_a, self.claim_b, outcome="contradiction", category=None)),
            ("non_contradiction_with_category", _finding_dict(self.claim_a, self.claim_b, outcome="no_contradiction", category="opposite_numerical")),
            ("unsupported_outcome", _finding_dict(self.claim_a, self.claim_b, outcome="partially_contradictory", category=None)),
            ("unsupported_category", _finding_dict(self.claim_a, self.claim_b, outcome="contradiction", category="bogus_category")),
            ("uncertain_missing_reason_none", _finding_dict(self.claim_a, self.claim_b, outcome="uncertain", category=None, uncertainty_reason=None)),
            ("uncertain_missing_reason_blank", _finding_dict(self.claim_a, self.claim_b, outcome="uncertain", category=None, uncertainty_reason="   ")),
            ("malformed_non_mapping", "not a structured finding"),
            ("malformed_extra_field", _finding_dict(self.claim_a, self.claim_b, bogus_extra="nope")),
        ]

        for label, bad in structural_cases:
            with self.subTest(case=label):
                res = self.verifier.verify_contradictions([bad], trusted_ext)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.verified_finding_count, 0)
                self.assertEqual(res.verified_findings, [])
                self.assertEqual(res.rejected_finding_count, 1)

        # Duplicate finding IDs alongside one valid finding must reject duplicate & mark is_valid=False
        valid_1 = _finding_dict(self.claim_a, self.claim_b, finding_id="cmp::dup_id")
        dup_2 = _finding_dict(self.claim_a, self.claim_c_no_span, finding_id="cmp::dup_id", outcome="no_contradiction", category=None)
        res_dup = self.verifier.verify_contradictions([valid_1, dup_2], trusted_ext)
        self.assertFalse(res_dup.is_valid)
        self.assertEqual(res_dup.verified_finding_count, 1)
        self.assertEqual(res_dup.rejected_finding_count, 1)
        self.assertIn("duplicate finding_id", res_dup.rejection_reasons[0])

        # Mixed valid + invalid finding never silently drops invalid while reporting valid
        tampered = _finding_dict(self.claim_b, self.claim_c_no_span, finding_id="cmp::bad_page", outcome="no_contradiction", category=None, page_a=999)
        res_mixed = self.verifier.verify_contradictions([valid_1, tampered], trusted_ext)
        self.assertFalse(res_mixed.is_valid)
        self.assertEqual(res_mixed.verified_finding_count, 1)
        self.assertEqual(res_mixed.rejected_finding_count, 1)
        self.assertEqual([f.finding_id for f in res_mixed.verified_findings], ["cmp::dup_id"])

        # Result schema rejects invalid=True when rejections exist
        with self.assertRaises(ValidationError):
            StructuredCitationVerificationResult(
                is_valid=True,
                verified_finding_count=0,
                rejected_finding_count=1,
                rejection_reasons=["Rejected item"],
                verified_findings=[],
            )

        # Invalid top-level inputs raise CitationVerificationError
        with self.assertRaises(CitationVerificationError):
            self.verifier.verify_contradictions("bad_findings", self.trusted)  # type: ignore[arg-type]
        with self.assertRaises(CitationVerificationError):
            self.verifier.verify_contradictions([], "bad_claims")  # type: ignore[arg-type]

    def test_source_excerpt_whitespace_normalization_and_strict_mismatch(self) -> None:
        self.assertEqual(
            normalize_source_excerpt("  First   line.\r\n\tSecond\t\tline.  "),
            "First line. Second line.",
        )

        # Equivalent whitespace variations (spaces, tabs, newlines) pass and preserve trusted excerpt
        spaced_excerpt = "We evaluate Method X.\n\t  Method X\r\n   achieved  88.4 EM on   Natural Questions. "
        finding_ws = _finding_dict(
            self.claim_a,
            self.claim_b,
            source_excerpt_a=spaced_excerpt,
        )
        res_ws = self.verifier.verify_contradictions([finding_ws], self.trusted)
        self.assertTrue(res_ws.is_valid)
        self.assertEqual(res_ws.verified_finding_count, 1)
        self.assertEqual(res_ws.verified_findings[0].source_excerpt_a, self.claim_a.source_excerpt)
        self.assertNotEqual(res_ws.verified_findings[0].source_excerpt_a, spaced_excerpt)

        # Lexically similar / changed punctuation / changed text still rejected
        for label, bad_excerpt in (
            ("lexically_similar_paraphrase", "Method X evaluated: it achieved 88.4 EM on Natural Questions."),
            ("missing_period", "We evaluate Method X Method X achieved 88.4 EM on Natural Questions."),
            ("altered_value", "We evaluate Method X. Method X achieved 88.5 EM on Natural Questions."),
        ):
            with self.subTest(case=label):
                res_bad = self.verifier.verify_contradictions(
                    [_finding_dict(self.claim_a, self.claim_b, source_excerpt_a=bad_excerpt)],
                    self.trusted,
                )
                self.assertFalse(res_bad.is_valid)
                self.assertEqual(res_bad.verified_finding_count, 0)
                self.assertEqual(res_bad.rejected_finding_count, 1)


if __name__ == "__main__":
    unittest.main()
