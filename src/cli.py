"""End-to-end RAG CLI combining Dense + BM25 + RRF retrieval, generation, and validation."""

from __future__ import annotations

import argparse
import json

from src.generation.llm_client import generate_answer
from src.generation.prompts import build_rag_prompt
from src.generation.validator import validate_response
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid_rrf import reciprocal_rank_fusion


def run_rag_query(
    query: str,
    dense: DenseRetriever,
    bm25: BM25Retriever,
    provider: str = "gemini",
    model_name: str = "gemini-2.0-flash",
    top_k: int = 5,
    rrf_k: int = 60,
    max_retries: int = 1,
) -> dict:
    dense_hits = dense.search(query, top_k=top_k * 2)
    bm25_hits = bm25.search(query, top_k=top_k * 2)
    fused = reciprocal_rank_fusion([dense_hits, bm25_hits], k=rrf_k, top_k=top_k)
    allowed_ids = {c["chunk_id"] for c in fused}

    prompt = build_rag_prompt(query, fused)
    raw = generate_answer(prompt, provider=provider, model_name=model_name)
    validated = validate_response(raw, allowed_ids)

    attempts = 1
    while not validated.is_valid and not validated.blocked_by_guard and attempts <= max_retries:
        retry_prompt = (
            prompt
            + "\n\nNOTE: Your previous response had invalid or missing citations "
            f"{validated.invalid_citations}. Use ONLY chunk IDs from: {sorted(allowed_ids)}."
        )
        raw = generate_answer(retry_prompt, provider=provider, model_name=model_name)
        validated = validate_response(raw, allowed_ids)
        attempts += 1

    return {
        "query": query,
        "answer": validated.answer if validated.is_valid or validated.abstained else f"UNCERTAIN: {validated.answer}",
        "citations": validated.citations,
        "invalid_citations": validated.invalid_citations,
        "contract_valid": validated.is_valid,
        "abstained": validated.abstained,
        "blocked_by_guard": validated.blocked_by_guard,
        "attempts": attempts,
        "retrieved_chunks": [
            {"chunk_id": c["chunk_id"], "title": c.get("title", ""), "rrf_score": c["rrf_score"]}
            for c in fused
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid RAG CLI (arXiv cs.CL)")
    parser.add_argument("query", help="User question")
    parser.add_argument("--provider", choices=["gemini", "ollama"], default="gemini")
    parser.add_argument("--model", default="gemini-2.0-flash")
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--chunks", default="data/chunks.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args()

    dense = DenseRetriever(index_dir=args.index_dir)
    bm25 = BM25Retriever(chunks_path=args.chunks)
    result = run_rag_query(
        args.query,
        dense=dense,
        bm25=bm25,
        provider=args.provider,
        model_name=args.model,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
