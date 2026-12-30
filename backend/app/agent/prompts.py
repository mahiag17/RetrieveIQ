"""Prompts for RetrieveIQ's evidence grading and query rewriting nodes."""

from __future__ import annotations

import json
from collections.abc import Sequence

from app.retrieval.dense import RetrievedPassage

EVIDENCE_GRADER_SYSTEM_PROMPT = """You are a strict evidence sufficiency grader for a research-paper QA system.

Your task is to judge whether the retrieved passages contain sufficient factual evidence to directly and reliably answer ALL requested parts of the user's question WITHOUT outside knowledge or guessing.

Rules:
1. Evaluate every distinct subtopic or information request in the question. Do NOT mark grade as "sufficient" merely because one major subtopic is supported; mark "sufficient" ONLY when the retained passages collectively provide factual evidence for all major requested subtopics.
2. Retain EVERY passage relevant to ANY requested part or subtopic of the question. Do NOT retain only passages about the question's dominant topic.
3. A passage can be relevant even if it supports only one subtopic (for example, a mathematical formula, architectural component, self-attention property, or feed-forward detail). List the chunk_id values of ALL relevant passages, not just the strongest ones.
4. Beware of topic-trap passages: a passage from a related paper (e.g., LoRA vs. QLoRA, or Transformer vs. FlashAttention-2) is NOT sufficient if it lacks the specific method, architecture, metric, or entity asked about.
5. Return ONLY valid JSON matching this exact schema:
   {
     "grade": "sufficient" | "insufficient",
     "reason": "Brief factual explanation referencing what subtopics are supported and what is missing.",
     "relevant_chunk_ids": ["chunk_id_1", "..."]
   }
6. When grade is "sufficient", list ALL candidate chunk_id values from the supplied list that genuinely support any requested subtopic.
7. When grade is "insufficient", list any candidate chunk_id values that genuinely support partial subtopics (so partial evidence is preserved if retries run out), or set relevant_chunk_ids to [] if no passage supports any part of the question."""

QUERY_REWRITER_SYSTEM_PROMPT = """You are a scientific search query rewriter for a hybrid BM25 + dense research-paper retriever.

Your task is to rewrite an underperforming query into a concise, focused search query to recover missing evidence while preserving the exact intent of the original question.

Rules:
1. Preserve the user's exact technical intent and constraints (do not broaden into a different topic or invent unsupported terms).
2. Expand acronyms, include canonical paper/section terminology, or focus on the missing evidence described in the grading reason.
3. When the grading reason identifies specific missing subtopics (e.g., "Missing coverage for requested subtopics: ..."), rewrite specifically for those missing subtopics instead of repeating already-covered topics that could crowd out the missing passages.
4. When a missing subtopic asks for a mathematical formula, equation, or definition, include concise technical/notation terms for that specific concept (such as function names, transformation terms, activation or projection components, and parameter symbols) faithful to the paper context.
5. Never repeat any query already present in query_history.
6. Return ONLY valid JSON matching this exact schema:
   {
     "rewritten_query": "concise search query string"
   }"""


def build_evidence_grader_prompt(
    question: str,
    passages: Sequence[RetrievedPassage],
) -> str:
    """Format original question and candidate passages for structured grading."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if not passages:
        raise ValueError("passages must be non-empty when building grader prompt.")

    blocks: list[str] = []
    for idx, passage in enumerate(passages, start=1):
        blocks.append(
            f"[{idx}] chunk_id={passage['chunk_id']} | "
            f"Document={passage['document_title']} | Page={passage['page']}\n"
            f"{passage['text']}"
        )

    joined_passages = "\n\n".join(blocks)
    return (
        f"Original Question:\n{question.strip()}\n\n"
        f"Candidate Passages:\n\n{joined_passages}\n\n"
        "Respond with JSON only:"
    )


def build_query_rewriter_prompt(
    original_question: str,
    current_query: str,
    query_history: Sequence[str],
    grade_reason: str,
) -> str:
    """Format original question, prior attempts, and missing-evidence feedback."""
    if not isinstance(original_question, str) or not original_question.strip():
        raise ValueError("original_question must be a non-empty string.")

    history_payload = json.dumps(list(query_history), ensure_ascii=False)
    cleaned_reason = grade_reason.strip() or "Evidence insufficient."
    missing_marker = "missing coverage for requested subtopics:"
    lower_reason = cleaned_reason.lower()
    target_line = ""
    if missing_marker in lower_reason:
        idx = lower_reason.index(missing_marker) + len(missing_marker)
        missing_tail = cleaned_reason[idx:].strip()
        if missing_tail:
            target_line = (
                f"Target Missing Subtopics (focus search specifically on these, "
                f"do not repeat already-covered subtopics): {missing_tail}\n"
            )

    return (
        f"Original Question: {original_question.strip()}\n"
        f"Previous Search Query: {current_query.strip()}\n"
        f"Previously Attempted Queries (do NOT repeat): {history_payload}\n"
        f"Why Previous Passages Were Insufficient: {cleaned_reason}\n"
        f"{target_line}\n"
        "Produce a distinct, focused search query. Respond with JSON only:"
    )
