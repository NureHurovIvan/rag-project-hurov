"""Clean raw arXiv JSONL records and split them into overlapping word chunks."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
from collections import Counter
from typing import Iterable

HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[A-Za-zА-Яа-яІіЇїЄєҐґ0-9\-]+")

STOPWORDS = {
    "the", "and", "of", "to", "in", "a", "is", "for", "that", "on", "with", "as",
    "we", "are", "by", "this", "an", "be", "from", "at", "which", "or", "it",
    "our", "can", "have", "not", "their", "also", "these", "has", "using", "into",
}


def clean_text(text: str) -> str:
    """Normalize encoding artifacts, strip HTML tags, collapse whitespace."""
    normalized = text.encode("utf-8", errors="ignore").decode("utf-8")
    normalized = html.unescape(normalized)
    normalized = HTML_TAG_RE.sub(" ", normalized)
    normalized = WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def make_chunk_id(doc_id: str, chunk_index: int, text: str) -> str:
    digest = hashlib.sha256(f"{doc_id}:{chunk_index}:{text[:120]}".encode("utf-8")).hexdigest()[:10]
    return f"{doc_id}::c{chunk_index}::{digest}"


def chunk_words(text: str, chunk_size: int = 250, overlap: int = 40) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        part = words[start : start + chunk_size]
        if not part:
            break
        chunks.append(" ".join(part))
        if start + chunk_size >= len(words):
            break
    return chunks


def process_records(
    records: Iterable[dict],
    min_length: int = 100,
    chunk_size: int = 250,
    overlap: int = 40,
) -> tuple[list[dict], dict]:
    raw_count = 0
    kept_docs = 0
    chunks_out: list[dict] = []
    word_counter: Counter[str] = Counter()

    for rec in records:
        raw_count += 1
        title = clean_text(str(rec.get("title", "")))
        abstract = clean_text(str(rec.get("abstract", "")))
        full_text = f"{title}. {abstract}".strip(". ").strip()
        if len(full_text) < min_length:
            continue
        kept_docs += 1
        doc_id = str(rec.get("doc_id") or f"doc-{kept_docs}")
        parts = chunk_words(full_text, chunk_size=chunk_size, overlap=overlap)
        for idx, part in enumerate(parts):
            chunks_out.append({
                "chunk_id": make_chunk_id(doc_id, idx, part),
                "doc_id": doc_id,
                "chunk_index": idx,
                "title": title,
                "published": rec.get("published", ""),
                "url": rec.get("url", ""),
                "text": part,
                "word_count": len(part.split()),
            })
            for w in WORD_RE.findall(part.lower()):
                if len(w) > 2 and w not in STOPWORDS:
                    word_counter[w] += 1

    avg_words = (
        round(sum(c["word_count"] for c in chunks_out) / len(chunks_out), 2)
        if chunks_out
        else 0.0
    )
    stats = {
        "raw_documents": raw_count,
        "kept_documents": kept_docs,
        "filtered_out": raw_count - kept_docs,
        "total_chunks": len(chunks_out),
        "avg_chunk_words": avg_words,
        "top_20_words": word_counter.most_common(20),
    }
    return chunks_out, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and chunk arXiv JSONL corpus")
    parser.add_argument("--input", default="data/raw/arxiv_cs_cl.jsonl")
    parser.add_argument("--output", default="data/chunks.jsonl")
    parser.add_argument("--stats-output", default="data/corpus_stats.json")
    parser.add_argument("--min-length", type=int, default=100)
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--overlap", type=int, default=40)
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    chunks, stats = process_records(
        records,
        min_length=args.min_length,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as out:
        for ch in chunks:
            out.write(json.dumps(ch, ensure_ascii=False) + "\n")
    with open(args.stats_output, "w", encoding="utf-8") as sf:
        json.dump(stats, sf, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
