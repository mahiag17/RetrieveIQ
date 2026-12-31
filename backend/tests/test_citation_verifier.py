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
from app.citations import (  # noqa: E402
    DEFAULT_ABSTENTION_ANSWER,
    CitationVerificationError,
    CitationVerifier,
)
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


if __name__ == "__main__":
    unittest.main()
