"""Download a subset of arXiv abstracts via the official arXiv Atom API."""

from __future__ import annotations

import argparse
import json
import os
import time
import xml.etree.ElementTree as ET
from typing import Any

import requests

ARXIV_API_URL = "http://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def parse_entry(entry: ET.Element) -> dict[str, Any]:
    arxiv_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
    short_id = arxiv_id.rsplit("/", 1)[-1]
    title = " ".join((entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").split())
    summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").split())
    published = (entry.findtext("atom:published", default="", namespaces=ATOM_NS) or "").strip()
    authors = [
        " ".join((a.findtext("atom:name", default="", namespaces=ATOM_NS) or "").split())
        for a in entry.findall("atom:author", ATOM_NS)
    ]
    categories = [c.attrib.get("term", "") for c in entry.findall("atom:category", ATOM_NS)]
    return {
        "doc_id": short_id,
        "url": arxiv_id,
        "title": title,
        "abstract": summary,
        "published": published,
        "authors": authors,
        "categories": categories,
    }


def download_arxiv(category: str, max_docs: int, output_path: str, page_size: int = 100) -> int:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    collected = 0
    start = 0
    with open(output_path, "w", encoding="utf-8") as out:
        while collected < max_docs:
            batch = min(page_size, max_docs - collected)
            params = {
                "search_query": f"cat:{category}",
                "start": start,
                "max_results": batch,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
            resp = requests.get(ARXIV_API_URL, params=params, timeout=30)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            entries = root.findall("atom:entry", ATOM_NS)
            if not entries:
                break
            for entry in entries:
                record = parse_entry(entry)
                if record["doc_id"] and record["abstract"]:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    collected += 1
            start += len(entries)
            print(f"Downloaded {collected}/{max_docs} records...")
            time.sleep(3.0)  # Respect arXiv API rate limit
    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description="Download arXiv abstracts to JSONL")
    parser.add_argument("--category", default="cs.CL")
    parser.add_argument("--max-docs", type=int, default=1000)
    parser.add_argument("--output", default="data/raw/arxiv_cs_cl.jsonl")
    args = parser.parse_args()
    total = download_arxiv(args.category, args.max_docs, args.output)
    print(f"Saved {total} documents to {args.output}")


if __name__ == "__main__":
    main()
