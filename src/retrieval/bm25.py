"""Sparse lexical retriever backed by BM25Okapi."""

from __future__ import annotations

import json
import re

from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яІіЇїЄєҐґ0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Retriever:
    def __init__(self, chunks_path: str = "data/chunks.jsonl"):
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.metadata = [json.loads(line) for line in f if line.strip()]
        corpus_tokens = [tokenize(item["text"]) for item in self.metadata]
        self.bm25 = BM25Okapi(corpus_tokens)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results: list[dict] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            item = dict(self.metadata[idx])
            item["rank"] = rank
            item["score"] = round(float(scores[idx]), 4)
            results.append(item)
        return results
