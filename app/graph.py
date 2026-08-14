"""The RAG workflow, expressed as a LangGraph state machine.

    retrieve ──► rerank ──► route ──┬──► generate ──► END
                                    │
                                    └──► web_search ──► generate_from_web ──► END

Why a graph rather than a linear chain: the routing edge lets the system decide
*at runtime* whether the document can answer the question at all, and each node
is independently testable. The `steps` field records the path actually taken,
which the API returns so the behaviour is observable rather than a black box.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.models import get_llm
from app.prompts import ANSWER_PROMPT, WEB_ANSWER_PROMPT
from app.reranker import rerank
from app.retriever import retrieve
from app.tools import web_search

logger = logging.getLogger(__name__)

NOT_FOUND = "I could not find this information in the document."


def _append(left: list, right: list) -> list:
    return (left or []) + (right or [])


class RAGState(TypedDict, total=False):
    question: str
    top_k: int
    candidates: list[Document]
    documents: list[Document]
    web_context: str
    answer: str
    used_web_fallback: bool
    steps: Annotated[list[str], _append]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def format_context(documents: list[Document]) -> str:
    """Render chunks for the prompt, page-tagged so the model can cite them."""
    blocks = []
    for i, doc in enumerate(documents, start=1):
        page = doc.metadata.get("page", "?")
        chunk_id = doc.metadata.get("chunk_id", f"chunk-{i}")
        blocks.append(f"[{i}] (page {page} | {chunk_id})\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #
def retrieve_node(state: RAGState) -> RAGState:
    s = get_settings()
    candidates = retrieve(state["question"], fetch_k=s.fetch_k)
    logger.info("Retrieved %s candidate chunks", len(candidates))
    return {"candidates": candidates, "steps": ["retrieve"]}


def rerank_node(state: RAGState) -> RAGState:
    s = get_settings()
    top_k = state.get("top_k") or s.top_k
    documents = rerank(state["question"], state.get("candidates", []), top_k)
    return {"documents": documents, "steps": ["rerank"]}


def route(state: RAGState) -> Literal["generate", "web_search", "no_context"]:
    """Decide whether the retrieved context is usable."""
    if state.get("documents"):
        return "generate"
    if get_settings().enable_web_fallback:
        return "web_search"
    return "no_context"


def no_context_node(state: RAGState) -> RAGState:
    return {"answer": NOT_FOUND, "documents": [], "steps": ["no_context"]}


def generate_node(state: RAGState) -> RAGState:
    context = format_context(state["documents"])
    chain = ANSWER_PROMPT | get_llm()
    response = chain.invoke({"context": context, "question": state["question"]})
    return {"answer": response.content.strip(), "steps": ["generate"]}


def web_search_node(state: RAGState) -> RAGState:
    results = web_search.invoke({"query": state["question"]})
    return {"web_context": results, "used_web_fallback": True, "steps": ["web_search"]}


def generate_from_web_node(state: RAGState) -> RAGState:
    context = state.get("web_context") or ""
    if not context.strip():
        return {"answer": NOT_FOUND, "steps": ["generate_from_web"]}
    chain = WEB_ANSWER_PROMPT | get_llm()
    response = chain.invoke({"context": context, "question": state["question"]})
    return {"answer": response.content.strip(), "steps": ["generate_from_web"]}


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def build_graph():
    builder = StateGraph(RAGState)

    builder.add_node("retrieve", retrieve_node)
    builder.add_node("rerank", rerank_node)
    builder.add_node("generate", generate_node)
    builder.add_node("web_search", web_search_node)
    builder.add_node("generate_from_web", generate_from_web_node)
    builder.add_node("no_context", no_context_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "rerank")
    builder.add_conditional_edges(
        "rerank",
        route,
        {
            "generate": "generate",
            "web_search": "web_search",
            "no_context": "no_context",
        },
    )
    builder.add_edge("web_search", "generate_from_web")
    builder.add_edge("generate", END)
    builder.add_edge("generate_from_web", END)
    builder.add_edge("no_context", END)

    graph = builder.compile()
    logger.info("LangGraph RAG workflow compiled")
    return graph


def run_rag(question: str, top_k: int | None = None) -> RAGState:
    """Execute the workflow once and return the final state."""
    graph = build_graph()
    return graph.invoke({"question": question, "top_k": top_k, "steps": []})
