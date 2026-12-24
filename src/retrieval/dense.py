"""Dense vector retriever backed by FAISS IndexFlatIP."""

from __future__ import annotations

import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class DenseRetriever:
    def __init__(self, index_dir: str = "data/index", model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        index_path = os.path.join(index_dir, "faiss_flat_ip.index")
        meta_path = os.path.join(index_dir, "metadata.jsonl")
        self.index = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = [json.loads(line) for line in f if line.strip()]
        self.model = SentenceTransformer(model_name)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        q_vec = self.model.encode([query], normalize_embeddings=True)
        q_vec = np.asarray(q_vec, dtype=np.float32)
        scores, indices = self.index.search(q_vec, top_k)
        results: list[dict] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = dict(self.metadata[idx])
            item["rank"] = rank
            item["score"] = round(float(score), 4)
            results.append(item)
        return results
