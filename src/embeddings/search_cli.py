"""Simple CLI script to run top-k dense vector search against the FAISS index."""

from __future__ import annotations

import argparse
import json

from src.retrieval.dense import DenseRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Top-k semantic search CLI")
    parser.add_argument("query", help="Natural language search query")
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    retriever = DenseRetriever(index_dir=args.index_dir, model_name=args.model)
    results = retriever.search(args.query, top_k=args.top_k)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
