"""Evaluate end-to-end RAG metrics over tests/gold-set.jsonl."""

from __future__ import annotations

import argparse
import json

from src.cli import run_rag_query
from src.evaluation.eval_retrieval import recall_at_k
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever


def evaluate_gold_set(gold_set_path: str, index_dir: str, chunks_path: str, provider: str, model: str) -> dict:
    with open(gold_set_path, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    dense = DenseRetriever(index_dir=index_dir)
    bm25 = BM25Retriever(chunks_path=chunks_path)

    r5_list, valid_cit_list, neg_abst_list = [], [], []
    per_item = []
    for item in items:
        res = run_rag_query(item["query"], dense=dense, bm25=bm25, provider=provider, model_name=model)
        ret_ids = [c["chunk_id"] for c in res["retrieved_chunks"]]
        valid_cit_list.append(1.0 if res["contract_valid"] else 0.0)
        if item.get("type") == "negative":
            neg_abst_list.append(1.0 if res["abstained"] else 0.0)
        else:
            rel = set(item.get("relevant_chunk_ids", []))
            if rel:
                r5_list.append(recall_at_k(ret_ids, rel, 5))
        per_item.append({"id": item.get("id"), "type": item.get("type"), "valid": res["contract_valid"], "abstained": res["abstained"]})

    return {
        "total_items": len(items),
        "recall_at_5": round(sum(r5_list) / len(r5_list), 4) if r5_list else 0.0,
        "valid_citation_rate": round(sum(valid_cit_list) / len(valid_cit_list), 4) if valid_cit_list else 0.0,
        "negative_abstention_rate": round(sum(neg_abst_list) / len(neg_abst_list), 4) if neg_abst_list else 0.0,
        "details": per_item,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-set", default="tests/gold-set.jsonl")
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--chunks", default="data/chunks.jsonl")
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default="gemini-2.0-flash")
    args = parser.parse_args()
    print(json.dumps(evaluate_gold_set(args.gold_set, args.index_dir, args.chunks, args.provider, args.model), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
