"""Lightweight, zero-LLM-call multi-part question decomposition and evidence coverage checking."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TypedDict

from app.retrieval.dense import RetrievedPassage

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_LIST_ITEM_RE = re.compile(r"^\s*(?:\d+[\.\)]|[-*•]|\([a-z0-9]+\))\s+(.+?)\s*$")
_CURRENT_QUESTION_RE = re.compile(
    r"(?:^|\n)Current question:\s*(.+)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_DUAL_CLAUSE_SPLIT_RE = re.compile(
    r"\s+(?:and|as well as)\s+(?=(?:how|what|why|when|where|explain|describe|discuss|compare)\b)",
    re.IGNORECASE,
)
_QUESTION_BOUNDARY_RE = re.compile(r"(?<=[?])\s+(?=[A-Z0-9])")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=(?:Explain|Describe|Compare|Discuss|Cover|Include|List|How|What|Why)\b)")
_META_ONLY_RE = re.compile(
    r"^(?:provide|include|give|use|add|cite)\b.*\b(?:citation|citations|page|pages|reference|references)\b",
    re.IGNORECASE,
)
_ENUM_DIRECTIVE_RE = re.compile(
    r"^(?:please\s+)?(?:cover|include|explain|describe|compare|discuss|summarize)\b[:\s]+(.+)$",
    re.IGNORECASE,
)
_FORMULA_CUE_RE = re.compile(
    r"\b(?:mathematical|formulation|formula|formulas|equation|equations)\b",
    re.IGNORECASE,
)
_FFN_EQ_RE = re.compile(
    r"(?:\bffn\s*\([^)]*\)\s*=|\bfeed\s*-?\s*forward\s+(?:equation|formula)\b[^.\n]{0,60}=)",
    re.IGNORECASE,
)
_FFN_PARAMS_RE = re.compile(
    r"(?:\b(?:relu|max\s*\(\s*0)\b.*?\bw\s*_?\s*1\b.*?\bw\s*_?\s*2\b|\bw\s*_?\s*1\b.*?\bb\s*_?\s*1\b.*?\bw\s*_?\s*2\b)",
    re.IGNORECASE | re.DOTALL,
)
_MHA_EQ_RE = re.compile(
    r"(?:\bmulti\s*-?\s*head\s*\([^)]*\)\s*=|\bconcat\s*\(\s*head|\bhead\s*[_\s]*[i1-9]\s*=\s*attention\s*\()",
    re.IGNORECASE,
)
_SDPA_EQ_RE = re.compile(
    r"(?:\battention\s*\(\s*q\s*,\s*k\s*,\s*v\s*\)\s*=|\bsoftmax\s*\(\s*q\s*k)",
    re.IGNORECASE,
)
_SDPA_CONTEXT_RE = re.compile(r"(?:\bsoftmax\b|\bq\s*k\s*t?\b|\bd\s*_?\s*k\b)", re.IGNORECASE)
_GENERIC_ALGEBRAIC_EQ_RE = re.compile(
    r"[A-Za-z0-9_\)\]]\s*=\s*[^\n]{2,}(?:[+\-*/×·∑√∈()]|\b(?:max|min|softmax|concat|relu|exp|log|sum)\b)",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "between",
        "by",
        "can",
        "could",
        "did",
        "different",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "including",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "these",
        "this",
        "those",
        "to",
        "using",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)

_META_TERMS = frozenset(
    {
        "according",
        "citation",
        "citations",
        "complete",
        "concept",
        "cover",
        "describe",
        "detail",
        "detailed",
        "details",
        "discuss",
        "equation",
        "equations",
        "explain",
        "explanation",
        "explanations",
        "formula",
        "formulas",
        "formulation",
        "include",
        "level",
        "mathematical",
        "mechanism",
        "overview",
        "page",
        "pages",
        "paper",
        "provide",
        "role",
        "work",
        "working",
        "works",
    }
)

# Common domain abbreviations collapsed/expanded symmetrically during matching.
_ACRONYM_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "ffn": ("feed", "forward"),
    "feedforward": ("feed", "forward"),
    "positionwise": ("position", "wise"),
    "multihead": ("multi", "head"),
    "selfattention": ("self", "attention"),
    "layernorm": ("layer", "norm"),
    "pretraining": ("pre", "training"),
    "finetuning": ("fine", "tuning"),
}

_COMPOUND_PAIRS: dict[tuple[str, str], str] = {
    ("position", "wise"): "positionwise",
    ("feed", "forward"): "feedforward",
    ("multi", "head"): "multihead",
    ("self", "attention"): "selfattention",
    ("layer", "norm"): "layernorm",
}

_STEM_ALIASES: dict[str, str] = {
    "relationships": "relat",
    "relationship": "relat",
    "relations": "relat",
    "relation": "relat",
    "relating": "relat",
    "relates": "relat",
    "relate": "relat",
    "captures": "captur",
    "capture": "captur",
    "capturing": "captur",
    "captured": "captur",
}


class CoverageResult(TypedDict):
    """Result of lightweight multi-part subtopic coverage analysis."""

    is_multipart: bool
    subtopics: list[str]
    covered_subtopics: list[str]
    missing_subtopics: list[str]
    all_covered: bool


def extract_current_question(question: str) -> str:
    """Strip optional conversation-history wrapper, returning the active user question."""
    if not isinstance(question, str):
        return ""
    stripped = question.strip()
    if stripped.lower().startswith("recent conversation history:"):
        match = _CURRENT_QUESTION_RE.search(stripped)
        if match:
            return match.group(1).strip()
    return stripped


def _stem_token(token: str) -> str:
    if token in _STEM_ALIASES:
        return _STEM_ALIASES[token]
    if len(token) <= 3:
        return token
    for suffix in ("ships", "ship", "tions", "tion", "ments", "ment", "ings", "ing", "ies"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    if token.endswith("es") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    return token


def _is_meta_instruction(clause: str) -> bool:
    cleaned = clause.strip(" .:;,-")
    if not cleaned:
        return True
    return bool(_META_ONLY_RE.match(cleaned))


def _split_inline_enumeration(clause: str) -> list[str]:
    match = _ENUM_DIRECTIVE_RE.match(clause.strip())
    if not match:
        return []
    body = match.group(1).strip().rstrip(".")
    # Strip trailing citation meta-instruction if attached after a semicolon/sentence.
    raw_parts = re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", body)
    parts = [p.strip(" .;") for p in raw_parts if p and p.strip(" .;")]
    parts = [p for p in parts if not _is_meta_instruction(p)]
    if len(parts) < 2:
        return []

    multiword_count = sum(
        1
        for part in parts
        if len([t for t in _TOKEN_RE.findall(part.lower()) if t not in _STOPWORDS]) >= 2
    )
    if len(parts) >= 3 and multiword_count >= 2:
        return parts
    if len(parts) == 2 and multiword_count == 2:
        return parts
    return []


def extract_question_subtopics(question: str) -> list[str]:
    """Identify distinct information subtopics requested by a question.

    Single-topic questions return a 1-element list so callers can keep simple
    single-topic execution fast and direct.
    """
    clean_q = extract_current_question(question)
    if not clean_q:
        return []

    # 1. Explicit numbered or bulleted subtopic items (e.g., "1. ...", "2. ...").
    list_items: list[str] = []
    for line in clean_q.splitlines():
        item_match = _LIST_ITEM_RE.match(line)
        if item_match:
            item = item_match.group(1).strip()
            if not _is_meta_instruction(item):
                list_items.append(item)
    if len(list_items) >= 2:
        return list_items

    # 2. Separate question/request sentences (ignoring standalone citation requests).
    flattened = " ".join(clean_q.split())
    question_sentences = [
        s.strip()
        for s in _QUESTION_BOUNDARY_RE.split(flattened)
        if s.strip() and not _is_meta_instruction(s)
    ]
    if len(question_sentences) >= 2:
        return question_sentences

    sentence_clauses = [
        s.strip()
        for s in _SENTENCE_SPLIT_RE.split(flattened)
        if s.strip() and not _is_meta_instruction(s)
    ]
    # Check whether any sentence is itself an inline "Cover ..." enumeration.
    for clause in sentence_clauses:
        enum_parts = _split_inline_enumeration(clause)
        if enum_parts:
            return enum_parts
    if len(sentence_clauses) >= 2:
        return sentence_clauses

    # 3. Coordinated sub-questions joined by "and how/what/why/explain/describe".
    dual_parts = [
        p.strip(" .?!")
        for p in _DUAL_CLAUSE_SPLIT_RE.split(flattened)
        if p.strip(" .?!") and not _is_meta_instruction(p)
    ]
    if len(dual_parts) >= 2:
        return dual_parts

    return [clean_q]


_COMPOUND_SPLITS: dict[str, tuple[str, ...]] = {
    "positionwise": ("position", "wise"),
    "feedforward": ("feed", "forward"),
    "multihead": ("multi", "head"),
    "selfattention": ("self", "attention"),
    "layernorm": ("layer", "norm"),
}


def _expand_compound_tokens(raw_tokens: list[str]) -> set[str]:
    """Expand compound words and hyphen/space pairs into normalized token forms."""
    expanded: set[str] = set(raw_tokens)
    for tok in raw_tokens:
        if tok in _ACRONYM_EXPANSIONS:
            expanded.update(_ACRONYM_EXPANSIONS[tok])
    for i in range(len(raw_tokens) - 1):
        pair = (raw_tokens[i], raw_tokens[i + 1])
        if pair in _COMPOUND_PAIRS:
            expanded.add(_COMPOUND_PAIRS[pair])
    return expanded


def _passage_token_forms(text: str) -> tuple[str, set[str], set[str]]:
    raw_tokens = _TOKEN_RE.findall(text.lower())
    expanded_raw = _expand_compound_tokens(raw_tokens)
    stemmed = {_stem_token(tok) for tok in expanded_raw}
    return text, expanded_raw, stemmed


def _subtopic_terms(subtopic: str) -> tuple[list[str], bool, str]:
    raw_tokens = _TOKEN_RE.findall(subtopic.lower())
    requires_formula = bool(_FORMULA_CUE_RE.search(subtopic))
    expanded_subtopic = _expand_compound_tokens(raw_tokens)

    filtered: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in _STOPWORDS or tok in _META_TERMS:
            continue
        if tok in _COMPOUND_SPLITS:
            variants: tuple[str, ...] = _COMPOUND_SPLITS[tok]
        else:
            variants = (tok, *_ACRONYM_EXPANSIONS.get(tok, ()))
        for variant in variants:
            if variant in _STOPWORDS or variant in _META_TERMS:
                continue
            stemmed = _stem_token(variant)
            if stemmed not in seen:
                seen.add(stemmed)
                filtered.append(stemmed)

    if not filtered:
        for tok in raw_tokens:
            if tok not in _STOPWORDS:
                stemmed = _stem_token(tok)
                if stemmed not in seen:
                    seen.add(stemmed)
                    filtered.append(stemmed)

    family = _detect_formula_family(expanded_subtopic)
    return filtered, requires_formula, family


def _detect_formula_family(expanded_tokens: set[str]) -> str:
    """Identify the concept family for targeted formula verification."""
    if "ffn" in expanded_tokens or (
        "feed" in expanded_tokens and "forward" in expanded_tokens
    ):
        return "ffn"
    if "multihead" in expanded_tokens or (
        "multi" in expanded_tokens and "head" in expanded_tokens
    ):
        return "multi_head_attention"
    if (
        ("scaled" in expanded_tokens and "dot" in expanded_tokens and "product" in expanded_tokens)
        or ("dot" in expanded_tokens and "product" in expanded_tokens and "attention" in expanded_tokens)
    ):
        return "scaled_dot_product_attention"
    return "generic"


def _passage_matches_formula_family(
    text: str,
    family: str,
    terms: Sequence[str],
    passage_raw: set[str],
    passage_stemmed: set[str],
) -> bool:
    """Verify the passage contains a formula specifically associated with the requested concept."""
    if family == "ffn":
        if _FFN_EQ_RE.search(text):
            return True
        if "=" in text and _FFN_PARAMS_RE.search(text):
            return True
        return False

    if family == "multi_head_attention":
        return bool(_MHA_EQ_RE.search(text))

    if family == "scaled_dot_product_attention":
        return bool(_SDPA_EQ_RE.search(text) and _SDPA_CONTEXT_RE.search(text))

    # Generic fallback: require an algebraic equation near at least one subtopic concept term.
    matches = list(_GENERIC_ALGEBRAIC_EQ_RE.finditer(text))
    if not matches:
        return False
    term_set = set(terms)
    for match in matches:
        win_start = max(0, match.start() - 180)
        win_end = min(len(text), match.end() + 180)
        window_raw = _expand_compound_tokens(_TOKEN_RE.findall(text[win_start:win_end].lower()))
        window_stemmed = {_stem_token(tok) for tok in window_raw}
        if any(t in window_stemmed or t in window_raw for t in term_set):
            return True
    return any(t in passage_stemmed or t in passage_raw for t in term_set) and bool(matches)


def _passage_supports_subtopic(
    terms: list[str],
    requires_formula: bool,
    family: str,
    passage_text: str,
    passage_raw: set[str],
    passage_stemmed: set[str],
) -> bool:
    if not terms:
        return True

    matched = sum(
        1 for term in terms if term in passage_stemmed or term in passage_raw
    )
    if len(terms) == 1:
        term_ok = matched == 1
    elif len(terms) == 2:
        term_ok = matched == 2
    else:
        required_hits = max(2, (len(terms) + 1) // 2)
        term_ok = matched >= required_hits

    if not term_ok:
        return False
    if requires_formula and not _passage_matches_formula_family(
        passage_text, family, terms, passage_raw, passage_stemmed
    ):
        return False
    return True


def check_subtopic_coverage(
    question: str,
    passages: Sequence[RetrievedPassage],
) -> CoverageResult:
    """Check whether ``passages`` support each major requested subtopic."""
    subtopics = extract_question_subtopics(question)
    if len(subtopics) <= 1:
        return {
            "is_multipart": False,
            "subtopics": subtopics,
            "covered_subtopics": list(subtopics) if passages else [],
            "missing_subtopics": [] if passages else list(subtopics),
            "all_covered": bool(passages),
        }

    prepared_passages = [
        _passage_token_forms(str(p.get("text", ""))) for p in passages
    ]
    covered: list[str] = []
    missing: list[str] = []

    for subtopic in subtopics:
        terms, requires_formula, family = _subtopic_terms(subtopic)
        supported = any(
            _passage_supports_subtopic(
                terms, requires_formula, family, p_text, raw_set, stem_set
            )
            for p_text, raw_set, stem_set in prepared_passages
        )
        if supported:
            covered.append(subtopic)
        else:
            missing.append(subtopic)

    return {
        "is_multipart": True,
        "subtopics": subtopics,
        "covered_subtopics": covered,
        "missing_subtopics": missing,
        "all_covered": len(missing) == 0,
    }
