"""System and user prompt builders enforcing strict passage-grounded citations."""

from __future__ import annotations

from collections.abc import Sequence

from app.retrieval.dense import RetrievedPassage

GROUNDED_QA_SYSTEM_PROMPT = """You are RetrieveIQ, an evidence-first research assistant.

Follow these rules strictly:
1. Answer the user's question using ONLY the supplied research-paper passages.
2. Do NOT use outside knowledge or invent facts.
3. Every factual claim must have an inline citation.
4. Use citation format [1], [2], etc.
5. Citation numbers must correspond exactly to the supplied passage numbers.
6. If multiple passages support a statement, multiple citations are allowed (e.g., [1][2]).
7. If the supplied passages do not contain enough evidence to answer the question, clearly state that the supplied passages do not contain sufficient information.
8. Never fabricate citations, paper titles, page numbers, results, or experimental details.
9. Explain technical concepts in clear language while preserving technical accuracy."""


def format_numbered_passages(passages: Sequence[RetrievedPassage]) -> str:
    """Format retrieved passages into numbered blocks with title, page, and text."""
    blocks: list[str] = []
    for idx, passage in enumerate(passages, start=1):
        blocks.append(
            f"[{idx}] Document: {passage['document_title']} | Page: {passage['page']}\n"
            f"{passage['text']}"
        )
    return "\n\n".join(blocks)


def build_qa_user_prompt(
    question: str,
    passages: Sequence[RetrievedPassage],
) -> str:
    """Construct the user prompt containing numbered passages and the question."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if not passages:
        raise ValueError("passages must not be empty when building the QA prompt.")

    formatted_passages = format_numbered_passages(passages)
    return (
        "Supplied Research-Paper Passages:\n\n"
        f"{formatted_passages}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer using ONLY the supplied passages with inline citations like [1]:"
    )
