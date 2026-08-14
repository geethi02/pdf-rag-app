"""Retrieval layer.

Two complementary signals are combined:

* **Dense (vector) search** - captures meaning. "How do you judge a RAG system?"
  finds a chunk about *evaluation metrics* even without a shared keyword.
* **Sparse (BM25) search** - captures exact tokens. Acronyms and names such as
  "HyDE", "NDCG" or "ITER-RETGEN" are precisely where embeddings get fuzzy.

The two ranked lists are merged with Reciprocal Rank Fusion (RRF), which needs
no score calibration between the two very different scales.
"""

from __future__ import annotations

import logging
import threading

from langchain_core.documents import Document

from app.config import get_settings
from app.ingest import count_documents, get_vectorstore

logger = logging.getLogger(__name__)

_RRF_K = 60  # standard RRF damping constant
_bm25_lock = threading.Lock()
_bm25_cache: dict = {"retriever": None, "size": -1}


# --------------------------------------------------------------------------- #
# Dense
# --------------------------------------------------------------------------- #
def dense_search(question: str, k: int) -> list[Document]:
    """Vector similarity search. Chroma returns cosine *distance*, so 1 - d
    converts it back to a similarity in [-1, 1] where higher is better."""
    store = get_vectorstore()
    try:
        pairs = store.similarity_search_with_score(question, k=k)
    except Exception:  # pragma: no cover - defensive
        pairs = [(doc, None) for doc in store.similarity_search(question, k=k)]

    docs: list[Document] = []
    for doc, distance in pairs:
        doc.metadata = dict(doc.metadata)
        if distance is not None:
            doc.metadata["similarity"] = round(1.0 - float(distance), 4)
        docs.append(doc)
    return docs


# --------------------------------------------------------------------------- #
# Sparse (BM25)
# --------------------------------------------------------------------------- #
def _get_bm25(k: int):
    """Build (and cache) a BM25 index over the chunks stored in Chroma."""
    from langchain_community.retrievers import BM25Retriever

    size = count_documents()
    with _bm25_lock:
        if _bm25_cache["retriever"] is None or _bm25_cache["size"] != size:
            raw = get_vectorstore().get(include=["documents", "metadatas"])
            texts = raw.get("documents") or []
            metas = raw.get("metadatas") or [{} for _ in texts]
            if not texts:
                return None
            retriever = BM25Retriever.from_texts(texts=texts, metadatas=metas)
            _bm25_cache.update({"retriever": retriever, "size": size})
            logger.info("Built BM25 index over %s chunks", len(texts))

        retriever = _bm25_cache["retriever"]

    retriever.k = k
    return retriever


def sparse_search(question: str, k: int) -> list[Document]:
    try:
        retriever = _get_bm25(k)
    except ImportError:
        logger.warning("rank-bm25 not installed - keyword search disabled.")
        return []
    if retriever is None:
        return []
    return retriever.invoke(question)


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #
def _key(doc: Document) -> str:
    return str(doc.metadata.get("chunk_id") or hash(doc.page_content))


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    weights: list[float],
) -> list[Document]:
    scores: dict[str, float] = {}
    lookup: dict[str, Document] = {}

    for docs, weight in zip(ranked_lists, weights):
        for rank, doc in enumerate(docs):
            key = _key(doc)
            scores[key] = scores.get(key, 0.0) + weight / (_RRF_K + rank + 1)
            lookup.setdefault(key, doc)

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    fused: list[Document] = []
    for key, score in ordered:
        doc = lookup[key]
        doc.metadata = dict(doc.metadata)
        doc.metadata["fusion_score"] = round(score, 6)
        fused.append(doc)
    return fused


def retrieve(question: str, fetch_k: int | None = None) -> list[Document]:
    """Return candidate chunks for a question, best first."""
    s = get_settings()
    fetch_k = fetch_k or s.fetch_k

    if count_documents() == 0:
        logger.warning("Vector store is empty - nothing to retrieve.")
        return []

    dense = dense_search(question, fetch_k)
    if not s.use_hybrid_search:
        return dense

    sparse = sparse_search(question, fetch_k)
    if not sparse:
        return dense

    return reciprocal_rank_fusion([dense, sparse], weights=[0.6, 0.4])
