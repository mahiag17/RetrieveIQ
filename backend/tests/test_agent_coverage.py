"""Offline tests for multi-part coverage checking, grader prompts, observability, and regressions."""

from __future__ import annotations

import sys
import unittest
import uuid
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent import (  # noqa: E402
    DEFAULT_ABSTENTION_ANSWER,
    DEFAULT_AGENT_CANDIDATE_K,
    DEFAULT_AGENT_TOP_K,
    DEFAULT_MAX_ACCUMULATED_EVIDENCE,
    BaseEvidenceGrader,
    BaseQueryRewriter,
    check_subtopic_coverage,
    create_agent_workflow,
    create_initial_state,
    extract_current_question,
    extract_question_subtopics,
    parse_grading_response,
)
from app.agent.prompts import (  # noqa: E402
    EVIDENCE_GRADER_SYSTEM_PROMPT,
    QUERY_REWRITER_SYSTEM_PROMPT,
    build_query_rewriter_prompt,
)
from app.llm.base import BaseLLM  # noqa: E402
from app.retrieval.dense import RetrievedPassage  # noqa: E402

COMBINED_TRANSFORMER_QUESTION = (
    "According to Attention Is All You Need, explain the complete Transformer "
    "architecture and how self-attention works.\n\n"
    "Cover:\n"
    "1. Encoder and decoder architecture.\n"
    "2. Scaled Dot-Product Attention, including Q, K and V.\n"
    "3. Multi-Head Attention and its mathematical formulation.\n"
    "4. How self-attention captures relationships between different positions.\n"
    "5. The role of feed-forward layers.\n\n"
    "Provide detailed explanations with page-level citations from the paper."
)


def _passage(
    cid: str,
    *,
    doc_id: str = "attention_is_all_you_need",
    title: str = "Attention Is All You Need",
    page: int = 5,
    text: str,
    score: float = 1.0,
) -> RetrievedPassage:
    return {
        "chunk_id": cid,
        "doc_id": doc_id,
        "document_title": title,
        "page": page,
        "text": text,
        "score": score,
    }


def _transformer_passages() -> dict[str, RetrievedPassage]:
    return {
        "p2_self_attn": _passage(
            "attention_is_all_you_need_p0002_c0007_5bab3252c7d7",
            page=2,
            text=(
                "Self-attention, sometimes called intra-attention is an attention "
                "mechanism relating different positions of a single sequence in order "
                "to compute a representation of the sequence."
            ),
            score=0.49,
        ),
        "p3_arch": _passage(
            "attention_is_all_you_need_p0003_c0000_317e8ed285ee",
            page=3,
            text=(
                "Figure 1: The Transformer - model architecture. The Transformer follows "
                "this overall architecture using stacked self-attention and point-wise, "
                "fully connected layers for both the encoder and decoder."
            ),
            score=2.05,
        ),
        "p4_qkv": _passage(
            "attention_is_all_you_need_p0004_c0001_a84536431dd1",
            page=4,
            text=(
                'We call our particular attention "Scaled Dot-Product Attention". '
                "The input consists of queries and keys of dimension dk, and values of "
                "dimension dv, packed into matrices Q, K and V."
            ),
            score=1.40,
        ),
        "p4_mha_intro": _passage(
            "attention_is_all_you_need_p0004_c0005_93be0fcf09e4",
            page=4,
            text=(
                "3.2.2 Multi-Head Attention Instead of performing a single attention "
                "function with dmodel-dimensional keys, values and queries, we linearly "
                "project queries, keys and values h times."
            ),
            score=1.10,
        ),
        "p5_subspaces": _passage(
            "attention_is_all_you_need_p0005_c0000_be0acde197ce",
            page=5,
            text=(
                "These are concatenated and once again projected, resulting in the final "
                "values. Multi-head attention allows the model to jointly attend to "
                "information from different representation subspaces at different positions."
            ),
            score=1.20,
        ),
        "p5_mha_formula": _passage(
            "attention_is_all_you_need_p0005_c0001_687711dbad9e",
            page=5,
            text=(
                "MultiHead(Q, K, V ) = Concat(head1, ..., headh)W O where "
                "headi = Attention(QWiQ, KWiK, VWiV). We employ h = 8 parallel attention "
                "layers, or heads, with dk = dv = dmodel/h = 64."
            ),
            score=1.80,
        ),
        "p5_ffn_intro": _passage(
            "attention_is_all_you_need_p0005_c0005_678462fe8b0f",
            page=5,
            text=(
                "3.3 Position-wise Feed-Forward Networks In addition to attention "
                "sub-layers, each of the layers in our encoder and decoder contains a "
                "fully connected feed-forward network applied separately and identically."
            ),
            score=1.30,
        ),
        "p5_ffn_formula": _passage(
            "attention_is_all_you_need_p0005_c0006_31303071f86a",
            page=5,
            text=(
                "This consists of two linear transformations with a ReLU activation in "
                "between. FFN(x) = max(0, xW1 + b1)W2 + b2. dmodel = 512, dff = 2048."
            ),
            score=1.60,
        ),
    }


class _SequenceDispatcher:
    def __init__(self, attempts: list[list[RetrievedPassage]]) -> None:
        self.attempts = attempts
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        method: str,
        question: str,
        db_session: Any,
        *,
        user_id: Any = None,
        top_k: int = 10,
        candidate_k: int = 40,
        doc_id: str | None = None,
    ) -> list[RetrievedPassage]:
        idx = len(self.calls)
        self.calls.append(
            {
                "method": method,
                "question": question,
                "top_k": top_k,
                "candidate_k": candidate_k,
                "doc_id": doc_id,
            }
        )
        return list(self.attempts[idx]) if idx < len(self.attempts) else []


class _SequenceGrader(BaseEvidenceGrader):
    def __init__(self, outcomes: list[dict[str, Any]]) -> None:
        self.outcomes = outcomes
        self.calls: list[tuple[str, list[str]]] = []

    def grade(self, question: str, passages: Any) -> Any:
        idx = len(self.calls)
        self.calls.append((question, [p["chunk_id"] for p in passages]))
        return self.outcomes[idx] if idx < len(self.outcomes) else self.outcomes[-1]


class _SequenceRewriter(BaseQueryRewriter):
    def __init__(self, rewrites: list[str]) -> None:
        self.rewrites = rewrites
        self.calls: list[dict[str, Any]] = []

    def rewrite(
        self,
        original_question: str,
        current_query: str,
        query_history: Any,
        grade_reason: str,
    ) -> str:
        idx = len(self.calls)
        self.calls.append(
            {
                "original_question": original_question,
                "current_query": current_query,
                "query_history": list(query_history),
                "grade_reason": grade_reason,
            }
        )
        return self.rewrites[idx] if idx < len(self.rewrites) else self.rewrites[-1]


class _SpyLLM(BaseLLM):
    def __init__(self, answer: str = "Grounded answer [1].") -> None:
        self.answer = answer
        self.calls: list[dict[str, Any]] = []

    def generate_answer(self, question: str, passages: Any) -> str:
        self.calls.append({"question": question, "passages": list(passages)})
        return self.answer


class TestCoverageAndPrompts(unittest.TestCase):
    def test_grader_prompt_and_parser_preserve_partial_subtopic_ids(self) -> None:
        lowered = EVIDENCE_GRADER_SYSTEM_PROMPT.lower()
        self.assertIn("any requested part", lowered)
        self.assertIn("dominant topic", lowered)
        self.assertIn("merely because one major subtopic is supported", lowered)
        self.assertIn("all relevant passages", lowered)

        passages = [_passage("c1", text="Subtopic A"), _passage("c2", text="Subtopic B")]
        parsed = parse_grading_response(
            '{"grade": "insufficient", "reason": "Missing subtopic C", "relevant_chunk_ids": ["c1", "bogus"]}',
            passages,
        )
        self.assertEqual(parsed["grade"], "insufficient")
        self.assertEqual(parsed["relevant_chunk_ids"], ["c1"])

    def test_subtopic_extraction_distinguishes_single_vs_multipart_and_history_wrapper(self) -> None:
        self.assertEqual(extract_question_subtopics("What is LoRA?"), ["What is LoRA?"])
        self.assertEqual(
            extract_question_subtopics("How does DPR use question and passage encoders?"),
            ["How does DPR use question and passage encoders?"],
        )
        self.assertEqual(
            extract_question_subtopics("What is the role of queries, keys, and values in attention?"),
            ["What is the role of queries, keys, and values in attention?"],
        )

        # Wrapper must not inject prior turns as current subtopics.
        wrapped = (
            "Recent conversation history:\n"
            "User: Tell me 1. alpha and 2. beta.\n"
            "Assistant: Sure.\n\n"
            "Current question: What is LoRA?"
        )
        self.assertEqual(extract_current_question(wrapped), "What is LoRA?")
        self.assertEqual(extract_question_subtopics(wrapped), ["What is LoRA?"])

        # Numbered combined Transformer question yields 5 subtopics.
        subtopics = extract_question_subtopics(COMBINED_TRANSFORMER_QUESTION)
        self.assertEqual(len(subtopics), 5)
        self.assertIn("Encoder and decoder architecture.", subtopics)
        self.assertIn("The role of feed-forward layers.", subtopics)

        # Inline coordinated & Cover-enumeration formats.
        inline = extract_question_subtopics(
            "Cover encoder/decoder, scaled dot-product attention, multi-head attention, "
            "self-attention relationships, and feed-forward layers."
        )
        self.assertEqual(len(inline), 5)

    def test_coverage_checker_detects_full_vs_missing_transformer_subtopics(self) -> None:
        chunks = _transformer_passages()

        # Without p2_self_attn or p5_mha_formula, subtopics 3 (formula) & 4 (self-attention positions) are missing.
        partial = check_subtopic_coverage(
            COMBINED_TRANSFORMER_QUESTION,
            [chunks["p3_arch"], chunks["p4_qkv"], chunks["p4_mha_intro"], chunks["p5_ffn_intro"]],
        )
        self.assertTrue(partial["is_multipart"])
        self.assertFalse(partial["all_covered"])
        self.assertEqual(len(partial["missing_subtopics"]), 2)
        self.assertTrue(any("Multi-Head Attention" in s for s in partial["missing_subtopics"]))
        self.assertTrue(any("self-attention" in s.lower() for s in partial["missing_subtopics"]))

        # Adding page 5 Multi-Head formula + page 2 self-attention + page 5 FFN formula covers all 5.
        full = check_subtopic_coverage(
            COMBINED_TRANSFORMER_QUESTION,
            [
                chunks["p3_arch"],
                chunks["p4_qkv"],
                chunks["p5_mha_formula"],
                chunks["p2_self_attn"],
                chunks["p5_ffn_formula"],
            ],
        )
        self.assertTrue(full["all_covered"])
        self.assertEqual(full["missing_subtopics"], [])


class TestAgentCoverageWorkflow(unittest.TestCase):
    def test_agent_defaults_and_single_topic_efficiency(self) -> None:
        uid = uuid.uuid4()
        state = create_initial_state("What is LoRA?", user_id=uid)
        self.assertEqual(state["top_k"], DEFAULT_AGENT_TOP_K)
        self.assertEqual(state["candidate_k"], DEFAULT_AGENT_CANDIDATE_K)
        self.assertEqual(DEFAULT_MAX_ACCUMULATED_EVIDENCE, 24)

        p1 = _passage("lora_c1", doc_id="lora", title="LoRA", page=2, text="LoRA freezes pretrained weights.")
        dispatcher = _SequenceDispatcher([[p1]])
        grader = _SequenceGrader(
            [{"grade": "sufficient", "reason": "Direct match.", "relevant_chunk_ids": ["lora_c1"]}]
        )
        rewriter = _SequenceRewriter(["unused"])
        llm = _SpyLLM("LoRA freezes pretrained weights [1].")

        graph = create_agent_workflow(dispatcher=dispatcher, grader=grader, rewriter=rewriter, llm=llm)
        out = graph.invoke(
            state,
            config={
                "configurable": {
                    "db_session": object(),
                    "conversation_id": "single-1",
                    "authenticated_user_id": str(uid),
                }
            },
        )

        self.assertFalse(out["abstained"])
        self.assertEqual(out["retry_count"], 0)
        self.assertEqual(len(dispatcher.calls), 1)
        self.assertEqual(dispatcher.calls[0]["top_k"], 10)
        self.assertEqual(dispatcher.calls[0]["candidate_k"], 40)
        self.assertEqual(len(rewriter.calls), 0)
        self.assertEqual(llm.calls[0]["question"], "What is LoRA?")

    def test_multipart_all_subtopics_covered_on_first_attempt(self) -> None:
        chunks = _transformer_passages()
        all_five = [
            chunks["p3_arch"],
            chunks["p4_qkv"],
            chunks["p5_mha_formula"],
            chunks["p2_self_attn"],
            chunks["p5_ffn_formula"],
        ]
        dispatcher = _SequenceDispatcher([all_five])
        grader = _SequenceGrader(
            [
                {
                    "grade": "sufficient",
                    "reason": "All 5 subtopics covered.",
                    "relevant_chunk_ids": [p["chunk_id"] for p in all_five],
                }
            ]
        )
        rewriter = _SequenceRewriter(["unused"])
        llm = _SpyLLM("Encoder-decoder [1], QKV [2], MultiHead [3], self-attention [4], FFN [5].")

        uid = uuid.uuid4()
        graph = create_agent_workflow(dispatcher=dispatcher, grader=grader, rewriter=rewriter, llm=llm)
        out = graph.invoke(
            create_initial_state(COMBINED_TRANSFORMER_QUESTION, user_id=uid),
            config={
                "configurable": {
                    "db_session": object(),
                    "conversation_id": "mp-full",
                    "authenticated_user_id": str(uid),
                }
            },
        )

        self.assertFalse(out["abstained"])
        self.assertEqual(out["retry_count"], 0)
        self.assertEqual(out["missing_subtopics"], [])
        self.assertEqual(len(rewriter.calls), 0)
        self.assertEqual(llm.calls[0]["question"], COMBINED_TRANSFORMER_QUESTION)
        self.assertEqual(len(out["citations"]), 5)

    def test_missing_major_subtopic_triggers_rewrite_instead_of_premature_generation(self) -> None:
        chunks = _transformer_passages()
        attempt_1 = [chunks["p3_arch"], chunks["p2_self_attn"], chunks["p4_qkv"]]
        attempt_2 = [chunks["p5_subspaces"], chunks["p5_mha_formula"], chunks["p5_ffn_formula"]]
        dispatcher = _SequenceDispatcher([attempt_1, attempt_2])

        # Even if grader mistakenly marks Attempt 1 "sufficient" without MHA formula & FFN,
        # multi-part coverage forces a rewrite while retries remain and retains earlier subtopics!
        grader = _SequenceGrader(
            [
                {
                    "grade": "sufficient",
                    "reason": "Covers architecture, self-attention, and QKV.",
                    "relevant_chunk_ids": [p["chunk_id"] for p in attempt_1],
                },
                {
                    "grade": "sufficient",
                    "reason": "Retains earlier passages plus page 5 Multi-Head and FFN.",
                    "relevant_chunk_ids": [p["chunk_id"] for p in (attempt_1 + attempt_2)],
                },
            ]
        )
        rewriter = _SequenceRewriter(["MultiHead Concat W^O position-wise feed-forward network FFN"])
        llm = _SpyLLM(
            "MultiHead [2], subspaces [1], FFN [3], encoder-decoder [4], self-attention [6], QKV [5]."
        )

        uid = uuid.uuid4()
        graph = create_agent_workflow(dispatcher=dispatcher, grader=grader, rewriter=rewriter, llm=llm)
        with self.assertLogs("app.agent.nodes", level="INFO") as logs:
            out = graph.invoke(
                create_initial_state(COMBINED_TRANSFORMER_QUESTION, user_id=uid),
                config={
                    "configurable": {
                        "db_session": object(),
                        "conversation_id": "mp-recover",
                        "authenticated_user_id": str(uid),
                    }
                },
            )

        self.assertFalse(out["abstained"])
        self.assertEqual(out["retry_count"], 1)
        self.assertEqual(len(dispatcher.calls), 2)
        self.assertEqual(len(rewriter.calls), 1)
        self.assertIn("Missing coverage for requested subtopics", rewriter.calls[0]["grade_reason"])
        self.assertEqual(out["missing_subtopics"], [])

        # Verify earlier subtopic passages, page 5 Multi-Head Attention, and FFN all survived grading.
        accepted_ids = {p["chunk_id"] for p in out["accepted_passages"]}
        self.assertIn(chunks["p3_arch"]["chunk_id"], accepted_ids)
        self.assertIn(chunks["p2_self_attn"]["chunk_id"], accepted_ids)
        self.assertIn(chunks["p5_subspaces"]["chunk_id"], accepted_ids)
        self.assertIn(chunks["p5_mha_formula"]["chunk_id"], accepted_ids)
        self.assertIn(chunks["p5_ffn_formula"]["chunk_id"], accepted_ids)

        # Citation provenance & numbering match accumulated accepted_passages order.
        self.assertEqual(len(out["citations"]), 6)
        by_num = {c["citation_number"]: c for c in out["citations"]}
        self.assertEqual(by_num[1]["chunk_id"], chunks["p5_subspaces"]["chunk_id"])
        self.assertEqual(by_num[1]["page"], 5)
        self.assertEqual(by_num[2]["chunk_id"], chunks["p5_mha_formula"]["chunk_id"])
        self.assertEqual(by_num[3]["chunk_id"], chunks["p5_ffn_formula"]["chunk_id"])
        self.assertEqual(by_num[4]["chunk_id"], chunks["p3_arch"]["chunk_id"])
        self.assertEqual(by_num[4]["page"], 3)

        # Observability check: safe fields present, no full passage text leaked.
        grade_logs = [line for line in logs.output if "Agent evidence grading" in line]
        self.assertEqual(len(grade_logs), 2)
        self.assertTrue(any("attempt=1" in l and "grade=insufficient" in l and "accepted=0" in l and "accepted_chunk_ids=[]" in l for l in grade_logs))
        self.assertTrue(any("attempt=2" in l and "grade=sufficient" in l and "accepted=6" in l and "accumulated=6" in l and chunks["p5_mha_formula"]["chunk_id"] in l for l in grade_logs))
        self.assertFalse(any("MultiHead(Q, K, V ) = Concat" in l for l in logs.output))

    def test_partial_evidence_exhausted_retries_generates_qualified_answer(self) -> None:
        chunks = _transformer_passages()
        # FFN evidence is never retrieved across 3 attempts; other 4 subtopics ARE available.
        a1 = [chunks["p3_arch"], chunks["p2_self_attn"]]
        a2 = [chunks["p4_qkv"]]
        a3 = [chunks["p5_mha_formula"]]
        dispatcher = _SequenceDispatcher([a1, a2, a3])

        grader = _SequenceGrader(
            [
                {
                    "grade": "insufficient",
                    "reason": "Covers architecture and self-attention; missing QKV, MHA formula, and FFN.",
                    "relevant_chunk_ids": [chunks["p3_arch"]["chunk_id"], chunks["p2_self_attn"]["chunk_id"]],
                },
                {
                    "grade": "insufficient",
                    "reason": "Missing MHA formula and FFN.",
                    "relevant_chunk_ids": [chunks["p3_arch"]["chunk_id"], chunks["p2_self_attn"]["chunk_id"], chunks["p4_qkv"]["chunk_id"]],
                },
                {
                    "grade": "insufficient",
                    "reason": "Missing FFN details.",
                    "relevant_chunk_ids": [
                        chunks["p3_arch"]["chunk_id"],
                        chunks["p2_self_attn"]["chunk_id"],
                        chunks["p4_qkv"]["chunk_id"],
                        chunks["p5_mha_formula"]["chunk_id"],
                    ],
                },
            ]
        )
        rewriter = _SequenceRewriter(["Scaled Dot-Product Attention Q K V", "MultiHead Concat FFN"])
        llm = _SpyLLM("Supported parts: MultiHead [1], encoder-decoder [2], self-attention [4], QKV [3]. Feed-forward layers are not covered in the supplied passages.")

        uid = uuid.uuid4()
        graph = create_agent_workflow(dispatcher=dispatcher, grader=grader, rewriter=rewriter, llm=llm)
        out = graph.invoke(
            create_initial_state(COMBINED_TRANSFORMER_QUESTION, user_id=uid, max_retries=2),
            config={
                "configurable": {
                    "db_session": object(),
                    "conversation_id": "mp-partial-exh",
                    "authenticated_user_id": str(uid),
                }
            },
        )

        self.assertFalse(out["abstained"])
        self.assertEqual(out["retry_count"], 2)
        self.assertEqual(len(llm.calls), 1)
        self.assertIn("Evidence coverage note", llm.calls[0]["question"])
        self.assertIn("feed-forward", llm.calls[0]["question"].lower())
        self.assertEqual(out["missing_subtopics"], ["The role of feed-forward layers."])
        self.assertEqual(len(out["accepted_passages"]), 4)
        self.assertEqual(len(out["citations"]), 4)

    def test_no_relevant_passages_abstains_without_generation(self) -> None:
        dispatcher = _SequenceDispatcher([[], [], []])
        grader = _SequenceGrader([])
        rewriter = _SequenceRewriter(["alt 1", "alt 2"])
        llm = _SpyLLM()

        uid = uuid.uuid4()
        graph = create_agent_workflow(dispatcher=dispatcher, grader=grader, rewriter=rewriter, llm=llm)
        out = graph.invoke(
            create_initial_state(COMBINED_TRANSFORMER_QUESTION, user_id=uid, max_retries=2),
            config={
                "configurable": {
                    "db_session": object(),
                    "conversation_id": "mp-empty",
                    "authenticated_user_id": str(uid),
                }
            },
        )

        self.assertTrue(out["abstained"])
        self.assertEqual(out["final_answer"], DEFAULT_ABSTENTION_ANSWER)
        self.assertEqual(len(llm.calls), 0)
        self.assertEqual(out["citations"], [])

    def test_accumulation_cap_24_preserves_early_subtopic_passages(self) -> None:
        chunks = _transformer_passages()
        noise_1 = [_passage(f"noise_a1_{i}", page=9, text="Unrelated table number.", score=0.1) for i in range(9)]
        noise_2 = [_passage(f"noise_a2_{i}", page=9, text="Unrelated table number.", score=0.2) for i in range(9)]
        attempt_1 = [chunks["p3_arch"], *noise_1]
        attempt_2 = [chunks["p5_ffn_formula"], *noise_2]

        dispatcher = _SequenceDispatcher([attempt_1, attempt_2])
        grader = _SequenceGrader(
            [
                {
                    "grade": "sufficient",
                    "reason": "Arch only.",
                    "relevant_chunk_ids": [chunks["p3_arch"]["chunk_id"]],
                },
                {
                    "grade": "sufficient",
                    "reason": "Arch and FFN.",
                    "relevant_chunk_ids": [chunks["p3_arch"]["chunk_id"], chunks["p5_ffn_formula"]["chunk_id"]],
                },
            ]
        )
        rewriter = _SequenceRewriter(["FFN ReLU max 0 xW1 b1"])
        llm = _SpyLLM("FFN [1] and encoder-decoder [2].")

        uid = uuid.uuid4()
        graph = create_agent_workflow(dispatcher=dispatcher, grader=grader, rewriter=rewriter, llm=llm)
        out = graph.invoke(
            create_initial_state("1. Encoder and decoder architecture.\n2. The role of feed-forward layers.", user_id=uid),
            config={
                "configurable": {
                    "db_session": object(),
                    "conversation_id": "cap-24",
                    "authenticated_user_id": str(uid),
                }
            },
        )

        self.assertFalse(out["abstained"])
        self.assertEqual(len(out["accumulated_passages"]), 20)
        self.assertEqual(
            {p["chunk_id"] for p in out["accepted_passages"]},
            {chunks["p3_arch"]["chunk_id"], chunks["p5_ffn_formula"]["chunk_id"]},
        )

    def test_ffn_formula_rejects_layernorm_and_attention_and_accepts_ffn_chunk(self) -> None:
        chunks = _transformer_passages()
        question = (
            "1. Encoder and decoder architecture.\n"
            "2. Position-wise Feed-Forward Networks, including the FFN equation."
        )
        layernorm_chunk = _passage(
            "attention_is_all_you_need_p0003_c0001_61890389c396",
            page=3,
            text=(
                "of a stack of N = 6 identical layers. Each layer has two sub-layers. "
                "The first is a multi-head self-attention mechanism, and the second is a simple, "
                "positionwise fully connected feed-forward network. We employ a residual "
                "connection around each of the two sub-layers, followed by layer normalization. "
                "That is, the output of each sub-layer is LayerNorm(x + Sublayer(x))."
            ),
        )
        sdpa_chunk = _passage(
            "attention_is_all_you_need_p0004_c0002_986abe1feccc",
            page=4,
            text=(
                "We compute the matrix of outputs as:\n"
                "Attention(Q, K, V ) = softmax(QKT\n√dk\n)V\n"
                "Additive attention computes the compatibility function using a "
                "feed-forward network with a single hidden layer."
            ),
        )

        # FFN intro alone must not satisfy FFN equation.
        intro_only = check_subtopic_coverage(question, [chunks["p3_arch"], chunks["p5_ffn_intro"]])
        self.assertFalse(intro_only["all_covered"])
        self.assertEqual(
            intro_only["missing_subtopics"],
            ["Position-wise Feed-Forward Networks, including the FFN equation."],
        )

        # LayerNorm(x + Sublayer(x)) and N = 6 alongside "feed-forward network" must not satisfy FFN equation.
        with_layernorm = check_subtopic_coverage(
            question, [chunks["p3_arch"], chunks["p5_ffn_intro"], layernorm_chunk]
        )
        self.assertFalse(with_layernorm["all_covered"])
        self.assertEqual(
            with_layernorm["missing_subtopics"],
            ["Position-wise Feed-Forward Networks, including the FFN equation."],
        )

        # Attention(Q, K, V) = softmax(...)V alongside "feed-forward network" must not satisfy FFN equation.
        with_sdpa = check_subtopic_coverage(
            question, [chunks["p3_arch"], chunks["p5_ffn_intro"], sdpa_chunk]
        )
        self.assertFalse(with_sdpa["all_covered"])
        self.assertEqual(
            with_sdpa["missing_subtopics"],
            ["Position-wise Feed-Forward Networks, including the FFN equation."],
        )

        # Actual FFN equation chunk satisfies the FFN formula request.
        with_ffn_eq = check_subtopic_coverage(question, [chunks["p3_arch"], chunks["p5_ffn_formula"]])
        self.assertTrue(with_ffn_eq["all_covered"])
        self.assertEqual(with_ffn_eq["missing_subtopics"], [])

        # Alternative ReLU / two-linear-layer notation also satisfies FFN formula.
        alt_ffn = _passage(
            "ffn_alt",
            page=5,
            text="The feed-forward network computes y = ReLU(x W_1 + b_1) W_2 + b_2.",
        )
        with_alt_ffn = check_subtopic_coverage(question, [chunks["p3_arch"], alt_ffn])
        self.assertTrue(with_alt_ffn["all_covered"])

    def test_other_formula_requests_are_concept_specific(self) -> None:
        chunks = _transformer_passages()
        sdpa_chunk = _passage(
            "attention_is_all_you_need_p0004_c0002_986abe1feccc",
            page=4,
            text=(
                "We compute the matrix of outputs as:\n"
                "Attention(Q, K, V ) = softmax(QKT\n√dk\n)V\n"
                "Scaled Dot-Product Attention scales by 1 / √dk."
            ),
        )
        mha_question = (
            "1. Encoder and decoder architecture.\n"
            "2. Multi-Head Attention, including the head formula and concatenation."
        )
        sdpa_question = (
            "1. Encoder and decoder architecture.\n"
            "2. Scaled Dot-Product Attention and its formula."
        )

        # Multi-Head formula accepts MultiHead/Concat/head_i, rejects FFN or SDPA formulas alone.
        self.assertTrue(
            check_subtopic_coverage(mha_question, [chunks["p3_arch"], chunks["p5_mha_formula"]])["all_covered"]
        )
        self.assertFalse(
            check_subtopic_coverage(
                mha_question, [chunks["p3_arch"], chunks["p4_mha_intro"], chunks["p5_ffn_formula"]]
            )["all_covered"]
        )
        self.assertFalse(
            check_subtopic_coverage(
                mha_question, [chunks["p3_arch"], chunks["p4_mha_intro"], sdpa_chunk]
            )["all_covered"]
        )

        # Scaled Dot-Product formula accepts Attention(Q, K, V) = softmax(...), rejects MHA or FFN formulas alone.
        self.assertTrue(
            check_subtopic_coverage(sdpa_question, [chunks["p3_arch"], chunks["p4_qkv"], sdpa_chunk])["all_covered"]
        )
        self.assertFalse(
            check_subtopic_coverage(
                sdpa_question, [chunks["p3_arch"], chunks["p4_qkv"], chunks["p5_mha_formula"]]
            )["all_covered"]
        )
        self.assertFalse(
            check_subtopic_coverage(
                sdpa_question, [chunks["p3_arch"], chunks["p4_qkv"], chunks["p5_ffn_formula"]]
            )["all_covered"]
        )

    def test_compound_positionwise_terminology_normalization(self) -> None:
        base_arch = _passage(
            "arch",
            page=3,
            text="The Transformer uses an encoder and decoder architecture.",
        )
        for q_variant in ("positionwise", "position-wise", "position wise"):
            q = f"1. Encoder and decoder architecture.\n2. Explain {q_variant} feed-forward networks."
            for p_variant in ("positionwise", "position-wise", "position wise"):
                p = _passage(
                    f"ffn_{p_variant}",
                    page=5,
                    text=f"Each layer contains a {p_variant} feed-forward network.",
                )
                cov = check_subtopic_coverage(q, [base_arch, p])
                self.assertTrue(
                    cov["all_covered"],
                    f"Expected match for query={q_variant!r} passage={p_variant!r}",
                )

    def test_targeted_rewriter_prompt_and_ffn_retry_resolution_flow(self) -> None:
        self.assertIn("missing subtopics", QUERY_REWRITER_SYSTEM_PROMPT.lower())
        prompt = build_query_rewriter_prompt(
            original_question="1. Encoder architecture.\n2. Position-wise Feed-Forward Networks, including the FFN equation.",
            current_query="original query",
            query_history=["original query"],
            grade_reason=(
                "Covers encoder architecture. Missing coverage for requested subtopics: "
                "Position-wise Feed-Forward Networks, including the FFN equation.."
            ),
        )
        self.assertIn("Target Missing Subtopics", prompt)
        self.assertIn("FFN equation", prompt)

        chunks = _transformer_passages()
        layernorm_chunk = _passage(
            "attention_is_all_you_need_p0003_c0001_61890389c396",
            page=3,
            text=(
                "N = 6 identical layers with a positionwise fully connected feed-forward network "
                "and LayerNorm(x + Sublayer(x))."
            ),
            score=1.5,
        )
        sdpa_chunk = _passage(
            "attention_is_all_you_need_p0004_c0002_986abe1feccc",
            page=4,
            text=(
                "Attention(Q, K, V ) = softmax(QKT\n√dk\n)V\n"
                "Dot-product attention is identical to our algorithm, except for the "
                "scaling factor of 1/sqrt(dk). Additive attention uses a feed-forward network."
            ),
            score=1.7,
        )
        full_question = (
            "According to the paper Attention Is All You Need, explain the complete Transformer architecture.\n\n"
            "Cover:\n"
            "1. Encoder and decoder architecture.\n"
            "2. Scaled Dot-Product Attention and its formula.\n"
            "3. Multi-Head Attention, including the head formula and concatenation.\n"
            "4. How self-attention relates different positions in a sequence.\n"
            "5. Position-wise Feed-Forward Networks, including the FFN equation."
        )

        # Attempt 1: arch + self-attention
        # Attempt 2: SDPA + MHA + LayerNorm + FFN intro (still lacks FFN equation chunk)
        # Attempt 3 (FFN-focused rewrite): brings in p0005_c0006!
        attempt_1 = [chunks["p3_arch"], chunks["p2_self_attn"]]
        attempt_2 = [chunks["p4_qkv"], sdpa_chunk, chunks["p5_mha_formula"], layernorm_chunk, chunks["p5_ffn_intro"]]
        attempt_3 = [chunks["p5_ffn_formula"]]

        dispatcher = _SequenceDispatcher([attempt_1, attempt_2, attempt_3])
        grader = _SequenceGrader(
            [
                {
                    "grade": "sufficient",
                    "reason": "Arch and self-attention.",
                    "relevant_chunk_ids": [p["chunk_id"] for p in attempt_1],
                },
                {
                    "grade": "sufficient",
                    "reason": "Has intro chunks.",
                    "relevant_chunk_ids": [p["chunk_id"] for p in (attempt_1 + attempt_2)],
                },
                {
                    "grade": "sufficient",
                    "reason": "All 5 subtopics including FFN equation covered.",
                    "relevant_chunk_ids": [p["chunk_id"] for p in (attempt_1 + attempt_2 + attempt_3)],
                },
            ]
        )
        rewriter = _SequenceRewriter(
            [
                "Scaled Dot-Product Attention Multi-Head Attention",
                "Position-wise Feed-Forward Networks FFN(x) max(0, xW1 + b1)W2 + b2",
            ]
        )
        llm = _SpyLLM(
            "FFN equation [1], arch [2], QKV [4], SDPA [3], MHA [5], self-attention [8]."
        )

        uid = uuid.uuid4()
        graph = create_agent_workflow(dispatcher=dispatcher, grader=grader, rewriter=rewriter, llm=llm)
        out = graph.invoke(
            create_initial_state(full_question, user_id=uid),
            config={
                "configurable": {
                    "db_session": object(),
                    "conversation_id": "ffn-retry-fix",
                    "authenticated_user_id": str(uid),
                }
            },
        )

        self.assertFalse(out["abstained"])
        self.assertEqual(out["retry_count"], 2)
        self.assertEqual(len(dispatcher.calls), 3)
        self.assertIn("Missing coverage for requested subtopics", rewriter.calls[1]["grade_reason"])
        self.assertIn("FFN equation", rewriter.calls[1]["grade_reason"])
        self.assertEqual(out["missing_subtopics"], [])
        self.assertIn(
            chunks["p5_ffn_formula"]["chunk_id"],
            {p["chunk_id"] for p in out["accepted_passages"]},
        )
        by_num = {c["citation_number"]: c for c in out["citations"]}
        self.assertEqual(by_num[1]["chunk_id"], chunks["p5_ffn_formula"]["chunk_id"])
        self.assertEqual(by_num[1]["page"], 5)


if __name__ == "__main__":
    unittest.main()
