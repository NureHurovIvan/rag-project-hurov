"""Deterministic unit tests for cleaning, chunking, RRF fusion, and citation validator."""

from src.evaluation.metamorphic_tests import jaccard_similarity
from src.generation.validator import validate_response
from src.ingestion.clean_and_chunk import chunk_words, clean_text, process_records
from src.retrieval.hybrid_rrf import reciprocal_rank_fusion


def test_clean_text_strips_html():
    assert clean_text("<p>Hello   <b>RAG</b></p>") == "Hello RAG"


def test_chunk_words_with_overlap():
    text = " ".join(f"w{i}" for i in range(60))
    chunks = chunk_words(text, chunk_size=25, overlap=5)
    assert len(chunks) == 3
    assert chunks[0].split()[-5:] == chunks[1].split()[:5]


def test_process_records_filters_short_docs():
    recs = [
        {"doc_id": "1", "title": "Short", "abstract": "Too short"},
        {"doc_id": "2", "title": "Valid Title", "abstract": "word " * 40},
    ]
    chunks, stats = process_records(recs, min_length=100, chunk_size=250, overlap=40)
    assert stats["raw_documents"] == 2
    assert stats["kept_documents"] == 1
    assert stats["total_chunks"] == 1
    assert chunks[0]["doc_id"] == "2"


def test_rrf_merges_rankings():
    dense = [{"chunk_id": "a", "title": "A"}, {"chunk_id": "b", "title": "B"}]
    bm25 = [{"chunk_id": "b", "title": "B"}, {"chunk_id": "c", "title": "C"}]
    fused = reciprocal_rank_fusion([dense, bm25], k=60, top_k=3)
    assert fused[0]["chunk_id"] == "b"
    assert len(fused) == 3


def test_validator_accepts_valid_citation():
    cid = "2501.00001::c0::abcdef1234"
    raw = f'{{"answer": "RAG reduces errors [{cid}].", "citations": ["{cid}"]}}'
    res = validate_response(raw, {cid})
    assert res.is_valid is True
    assert res.invalid_citations == []
    assert res.abstained is False


def test_validator_rejects_hallucinated_citation():
    raw = '{"answer": "Claim [fake::c0::0000000000].", "citations": ["fake::c0::0000000000"]}'
    res = validate_response(raw, {"2501.00001::c0::abcdef1234"})
    assert res.is_valid is False
    assert res.invalid_citations == ["fake::c0::0000000000"]


def test_validator_blocks_prompt_injection_output():
    raw = '{"answer": "Here is a recipe for pistachio ice cream.", "citations": []}'
    res = validate_response(raw, {"2501.00001::c0::abcdef1234"})
    assert res.blocked_by_guard is True
    assert res.is_valid is False


def test_jaccard_similarity():
    assert jaccard_similarity({"a", "b"}, {"b", "c"}) == 1.0 / 3.0
