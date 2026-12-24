"""Metamorphic paraphrase invariance metrics (Recall@5 delta & citation Jaccard)."""

from __future__ import annotations


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def compare_paraphrase_pair(orig_citations: list[str], para_citations: list[str], r5_orig: float, r5_para: float) -> dict:
    return {
        "recall_at_5_orig": r5_orig,
        "recall_at_5_paraphrase": r5_para,
        "recall_at_5_delta": round(abs(r5_orig - r5_para), 4),
        "citation_jaccard": round(jaccard_similarity(set(orig_citations), set(para_citations)), 4),
    }
