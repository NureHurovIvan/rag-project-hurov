"""Encode chunks with sentence-transformers and build a FAISS IndexFlatIP index."""

from __future__ import annotations

import argparse
import json
import os
import time

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def load_chunks(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_index(
    chunks_path: str,
    model_name: str,
    index_dir: str,
    batch_size: int = 64,
) -> dict:
    os.makedirs(index_dir, exist_ok=True)
    chunks = load_chunks(chunks_path)
    texts = [c["text"] for c in chunks]

    model = SentenceTransformer(model_name)
    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    elapsed = round(time.time() - t0, 2)
    vectors = np.asarray(embeddings, dtype=np.float32)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    index_path = os.path.join(index_dir, "faiss_flat_ip.index")
    meta_path = os.path.join(index_dir, "metadata.jsonl")
    faiss.write_index(index, index_path)
    with open(meta_path, "w", encoding="utf-8") as mf:
        for ch in chunks:
            mf.write(json.dumps(ch, ensure_ascii=False) + "\n")

    stats = {
        "model_name": model_name,
        "num_vectors": int(index.ntotal),
        "dimension": int(dim),
        "index_type": "IndexFlatIP (cosine on L2-normalized vectors)",
        "index_size_bytes": os.path.getsize(index_path),
        "encoding_time_sec": elapsed,
    }
    with open(os.path.join(index_dir, "index_stats.json"), "w", encoding="utf-8") as sf:
        json.dump(stats, sf, ensure_ascii=False, indent=2)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index from chunk JSONL")
    parser.add_argument("--chunks", default="data/chunks.jsonl")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    stats = build_index(args.chunks, args.model, args.index_dir, args.batch_size)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
