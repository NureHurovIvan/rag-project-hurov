"""Compute Recall@5 and Recall@10 over tests/eval-set.jsonl."""

from __future__ import annotations

import argparse
import json

from src.retrieval.dense import DenseRetriever


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    return 1.0 if any(cid in relevant_ids for cid in retrieved_ids[:k]) else 0.0


def evaluate_retrieval(eval_set_path: str, index_dir: str, model_name: str) -> dict:
    with open(eval_set_path, "r", encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    retriever = DenseRetriever(index_dir=index_dir, model_name=model_name)

    r5_scores, r10_scores = [], []
    for item in pairs:
        hits = retriever.search(item["query"], top_k=10)
        ids = [h["chunk_id"] for h in hits]
        rel = set(item["relevant_chunk_ids"])
        r5_scores.append(recall_at_k(ids, rel, 5))
        r10_scores.append(recall_at_k(ids, rel, 10))

    n = len(pairs)
    return {
        "num_queries": n,
        "recall_at_5": round(sum(r5_scores) / n, 4) if n else 0.0,
        "recall_at_10": round(sum(r10_scores) / n, 4) if n else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate dense retrieval Recall@5/10")
    parser.add_argument("--eval-set", default="tests/eval-set.jsonl")
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()
    print(json.dumps(evaluate_retrieval(args.eval_set, args.index_dir, args.model), indent=2))


if __name__ == "__main__":
    main()
