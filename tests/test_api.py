"""API-level tests with the model calls stubbed, so they need no API key."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app import cache, main


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(main, "ensure_index", lambda: {"status": "stubbed"})
    monkeypatch.setattr(main, "build_graph", lambda: None)
    monkeypatch.setattr(main, "count_documents", lambda: 42)

    def fake_run_rag(question, top_k=None):
        return {
            "answer": "Retrieval-Augmented Generation combines retrieval with "
                      "generation [p. 1].",
            "documents": [
                Document(
                    page_content="RAG enhances LLMs by retrieving relevant chunks.",
                    metadata={
                        "page": 1,
                        "chunk_id": "chunk-0000",
                        "source": "rag_survey.pdf",
                        "fusion_score": 0.9,
                    },
                )
            ],
            "steps": ["retrieve", "rerank", "generate"],
            "used_web_fallback": False,
        }

    monkeypatch.setattr(main, "run_rag", fake_run_rag)
    cache.clear()
    with TestClient(main.app) as test_client:
        yield test_client


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] == 42


def test_ask_returns_answer_and_sources(client):
    response = client.post("/ask", json={"question": "What is RAG?"})
    assert response.status_code == 200
    body = response.json()
    assert "Retrieval-Augmented Generation" in body["answer"]
    assert body["sources"][0]["page"] == 1
    assert body["sources"][0]["chunk_id"] == "chunk-0000"
    assert body["cached"] is False
    assert body["steps"] == ["retrieve", "rerank", "generate"]


def test_second_identical_call_is_served_from_cache(client):
    client.post("/ask", json={"question": "What is RAG?"})
    body = client.post("/ask", json={"question": "  what is rag? "}).json()
    assert body["cached"] is True


def test_short_question_is_rejected(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422


def test_ask_returns_503_when_nothing_indexed(client, monkeypatch):
    monkeypatch.setattr(main, "count_documents", lambda: 0)
    cache.clear()
    response = client.post("/ask", json={"question": "Anything indexed?"})
    assert response.status_code == 503
