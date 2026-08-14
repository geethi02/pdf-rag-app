"""Optional cross-encoder reranking.

Bi-encoder retrieval scores the question and the chunk *separately*, so it can
only approximate relevance. A cross-encoder reads the pair together and is much
more accurate — but it is far too slow to run over the whole corpus, which is
why it only re-scores the `fetch_k` candidates that retrieval already shortlisted.

If `sentence-transformers` is not installed, or `RERANKER_ENABLED=false`, this
module degrades silently to a pass-through so the app never breaks.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_core.documents import Document

from app.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_cross_encoder():
    s = get_settings()
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        logger.warning(
            "RERANKER_ENABLED=true but sentence-transformers is not installed. "
            "Falling back to retrieval order."
        )
        return None
    logger.info("Loading cross-encoder %s", s.reranker_model)
    return CrossEncoder(s.reranker_model)


def rerank(question: str, documents: list[Document], top_k: int) -> list[Document]:
    """Return the `top_k` most relevant documents."""
    s = get_settings()
    if not documents:
        return []

    if not s.reranker_enabled:
        return documents[:top_k]

    model = _load_cross_encoder()
    if model is None:
        return documents[:top_k]

    pairs = [(question, doc.page_content) for doc in documents]
    scores = model.predict(pairs)

    scored = sorted(zip(documents, scores), key=lambda ds: float(ds[1]), reverse=True)
    out: list[Document] = []
    for doc, score in scored[:top_k]:
        doc.metadata = dict(doc.metadata)
        doc.metadata["rerank_score"] = round(float(score), 4)
        out.append(doc)
    return out
