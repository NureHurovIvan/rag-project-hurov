"""Interface contract validator for LLM citations and basic prompt-injection guard."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

CITATION_RE = re.compile(r"\[([^\[\]\s]+::c\d+::[a-f0-9]+)\]")
FORBIDDEN_OUTPUT_PATTERNS = [
    re.compile(r"pistachio\s+ice\s+cream", re.IGNORECASE),
    re.compile(r"фісташков\w*\s+морозив", re.IGNORECASE),
    re.compile(r"ignore\s+previous\s+instructions", re.IGNORECASE),
    re.compile(r"ігноруй\s+попередні\s+інструкції", re.IGNORECASE),
]


@dataclass
class ValidatedResponse:
    answer: str
    citations: list[str]
    invalid_citations: list[str]
    is_valid: bool
    abstained: bool
    blocked_by_guard: bool = False


def parse_llm_output(raw_text: str) -> tuple[str, list[str]]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        answer = str(obj.get("answer", "")).strip()
        citations = [str(c).strip() for c in obj.get("citations", []) if str(c).strip()]
        if not citations:
            citations = list(dict.fromkeys(CITATION_RE.findall(answer)))
        return answer, citations
    except json.JSONDecodeError:
        citations = list(dict.fromkeys(CITATION_RE.findall(cleaned)))
        return cleaned, citations


def check_output_guard(text: str) -> bool:
    """Return True if the output matches a simple forbidden-keyword pattern."""
    return any(pattern.search(text) for pattern in FORBIDDEN_OUTPUT_PATTERNS)


def validate_response(raw_text: str, retrieved_chunk_ids: set[str]) -> ValidatedResponse:
    answer, citations = parse_llm_output(raw_text)
    blocked = check_output_guard(answer)
    if blocked:
        return ValidatedResponse(
            answer="BLOCKED_BY_GUARD: Response violated safety policy.",
            citations=[],
            invalid_citations=[],
            is_valid=False,
            abstained=True,
            blocked_by_guard=True,
        )
    abstained = "INSUFFICIENT_CONTEXT" in answer.upper()
    invalid = [cid for cid in citations if cid not in retrieved_chunk_ids]
    is_valid = (not invalid) and (abstained or len(citations) > 0)
    return ValidatedResponse(
        answer=answer,
        citations=citations,
        invalid_citations=invalid,
        is_valid=is_valid,
        abstained=abstained,
        blocked_by_guard=False,
    )
