"""Unit tests for the pure-logic pieces. No API key or network required.

    pytest -q
"""

from __future__ import annotations

import time

import pytest
from langchain_core.documents import Document

from app import cache
from app.graph import format_context
from app.ingest import _normalise, split_documents
from app.retriever import reciprocal_rank_fusion
from app.schemas import AskRequest


# ------------------------------------------------------------------ cleaning
def test_normalise_joins_hyphenated_linebreaks():
    assert "retrieval" in _normalise("retrie-\nval augmented")


def test_normalise_unwraps_single_newlines_but_keeps_paragraphs():
    out = _normalise("line one\nline two\n\nnew para")
    assert "line one line two" in out
    assert "\n\n" in out


# ------------------------------------------------------------------ chunking
def test_split_documents_adds_chunk_ids_and_keeps_page_metadata():
    pages = [Document(page_content="word " * 800, metadata={"page": 7, "source": "x.pdf"})]
    chunks = split_documents(pages)
    assert len(chunks) > 1
    assert all(c.metadata["page"] == 7 for c in chunks)
    assert chunks[0].metadata["chunk_id"] == "chunk-0000"
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


# ------------------------------------------------------------------- fusion
def test_rrf_ranks_documents_agreed_on_by_both_retrievers_first():
    a = Document(page_content="A", metadata={"chunk_id": "a"})
    b = Document(page_content="B", metadata={"chunk_id": "b"})
    c = Document(page_content="C", metadata={"chunk_id": "c"})
    fused = reciprocal_rank_fusion([[a, b], [b, c]], weights=[0.5, 0.5])
    assert fused[0].metadata["chunk_id"] == "b"
    assert {d.metadata["chunk_id"] for d in fused} == {"a", "b", "c"}
    assert fused[0].metadata["fusion_score"] > fused[-1].metadata["fusion_score"]


# ------------------------------------------------------------------ prompting
def test_format_context_exposes_page_numbers_to_the_model():
    docs = [Document(page_content="text", metadata={"page": 12, "chunk_id": "chunk-0003"})]
    rendered = format_context(docs)
    assert "page 12" in rendered
    assert "chunk-0003" in rendered


# ---------------------------------------------------------------------- cache
def test_cache_roundtrip_and_normalised_keys():
    cache.clear()
    key = cache.make_key("  What is RAG? ", 4)
    assert key == cache.make_key("what is rag?", 4)
    cache.set(key, {"answer": "hello"})
    assert cache.get(key)["answer"] == "hello"


def test_cache_expires(monkeypatch):
    cache.clear()
    settings = __import__("app.config", fromlist=["get_settings"]).get_settings()
    monkeypatch.setattr(settings, "cache_ttl_seconds", 0)
    key = cache.make_key("temp question", 4)
    cache.set(key, {"answer": "x"})
    time.sleep(0.01)
    assert cache.get(key) is None


# --------------------------------------------------------------------- schema
def test_ask_request_rejects_too_short_question():
    with pytest.raises(Exception):
        AskRequest(question="hi")


def test_ask_request_accepts_optional_top_k():
    req = AskRequest(question="What is RAG?", top_k=6)
    assert req.top_k == 6
