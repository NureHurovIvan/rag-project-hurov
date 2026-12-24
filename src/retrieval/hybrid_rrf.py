"""Hybrid rank fusion using Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = 60,
    top_k: int = 5,
    id_key: str = "chunk_id",
) -> list[dict]:
    """Merge multiple ranked retrieval lists using RRF(d) = sum(1 / (k + rank_i(d)))."""
    if k <= 0:
        raise ValueError("RRF parameter k must be positive")
    fused_scores: dict[str, float] = {}
    items_by_id: dict[str, dict] = {}

    for r_list in ranked_lists:
        for rank, item in enumerate(r_list, start=1):
            doc_id = item[id_key]
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            if doc_id not in items_by_id:
                items_by_id[doc_id] = dict(item)

    sorted_ids = sorted(fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True)[:top_k]
    merged: list[dict] = []
    for final_rank, doc_id in enumerate(sorted_ids, start=1):
        entry = dict(items_by_id[doc_id])
        entry["rank"] = final_rank
        entry["rrf_score"] = round(fused_scores[doc_id], 6)
        merged.append(entry)
    return merged
