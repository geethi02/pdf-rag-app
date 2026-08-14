"""Indexing pipeline: PDF -> text -> chunks -> embeddings -> Chroma.

This module owns everything that happens *before* a question is ever asked.
"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.models import get_embeddings

logger = logging.getLogger(__name__)



# --------------------------------------------------------------------------- #
# 1. Load + extract text
# --------------------------------------------------------------------------- #
def load_pdf(pdf_path: str | os.PathLike[str]) -> list[Document]:
    """Load a PDF into one Document per page (text extraction included)."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(
            f"PDF not found at '{path}'. Put your PDF there or set PDF_PATH in .env."
        )

    pages = PyPDFLoader(str(path)).load()
    cleaned: list[Document] = []

    for page in pages:
        text = _normalise(page.page_content)
        if not text.strip():
            continue  # skip image-only / blank pages
        # PyPDFLoader pages are 0-indexed; humans count from 1.
        page_number = int(page.metadata.get("page", 0)) + 1
        cleaned.append(
            Document(
                page_content=text,
                metadata={"source": path.name, "page": page_number},
            )
        )

    logger.info("Loaded %s pages with text from %s", len(cleaned), path.name)
    return cleaned


def _normalise(text: str) -> str:
    """Repair the usual PDF text-extraction artefacts."""
    text = text.replace("\u00ad", "")            # soft hyphen
    text = re.sub(r"-\n(?=[a-z])", "", text)     # de-hyphenate line breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # unwrap single newlines
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


# --------------------------------------------------------------------------- #
# 2. Chunk
# --------------------------------------------------------------------------- #
def split_documents(pages: Iterable[Document]) -> list[Document]:
    """Split pages into overlapping, semantically-aware chunks."""
    s = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        # Try to break on the most meaningful boundary available.
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(list(pages))

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"chunk-{i:04d}"
        chunk.metadata["chunk_index"] = i

    logger.info("Split into %s chunks", len(chunks))
    return chunks


# --------------------------------------------------------------------------- #
# 3. Embed + store
# --------------------------------------------------------------------------- #
def get_vectorstore() -> Chroma:
    """Open (or create) the persistent Chroma collection."""
    s = get_settings()
    Path(s.persist_directory).mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=s.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=s.persist_directory,
        # Cosine is the right metric for text embeddings: it compares direction
        # rather than magnitude, so chunk length does not distort relevance.
        collection_metadata={"hnsw:space": "cosine"},
    )


def count_documents(store: Chroma | None = None) -> int:
    """Number of chunks currently indexed."""
    store = store or get_vectorstore()
    try:
        return store._collection.count()  # noqa: SLF001 - no public API for this
    except Exception:  # pragma: no cover - defensive
        return 0


def _retry_delay_from_error(exc: Exception, fallback: float) -> float:
    """Honour the server's own `retry_delay` hint when it gives one."""
    match = re.search(r"retry in ([0-9.]+)s", str(exc))
    if match:
        return float(match.group(1)) + 2.0
    match = re.search(r"seconds:\s*(\d+)", str(exc))
    if match:
        return float(match.group(1)) + 2.0
    return fallback


def _add_with_retry(store: Chroma, batch: list[Document], attempts: int = 5) -> None:
    """Add a batch, backing off on rate limits (429) and transient errors."""
    delay = 20.0
    for attempt in range(1, attempts + 1):
        try:
            store.add_documents(batch)
            return
        except Exception as exc:
            transient = any(
                marker in str(exc).lower()
                for marker in (
                    "429", "quota", "rate limit", "resource_exhausted",
                    "resource has been exhausted", "deadline", "unavailable", "503",
                )
            )
            if not transient or attempt == attempts:
                raise
            wait = _retry_delay_from_error(exc, delay)
            logger.warning(
                "Rate limited (attempt %s/%s). Waiting %.0fs before retrying...",
                attempt, attempts, wait,
            )
            time.sleep(wait)
            delay = min(delay * 2, 90.0)


def ingest_pdf(pdf_path: str | None = None, *, force: bool = False) -> dict:
    """Full indexing run. Idempotent unless `force=True`.

    Returns a small stats dict that the /ingest endpoint hands back to callers.
    """
    s = get_settings()
    pdf_path = pdf_path or s.pdf_path
    store = get_vectorstore()
    existing = count_documents(store)

    if existing and not force:
        logger.info("Index already contains %s chunks - skipping ingestion.", existing)
        return {
            "status": "skipped",
            "reason": "index already populated (use force=true to rebuild)",
            "chunks": existing,
            "source": Path(pdf_path).name,
        }

    if force and existing:
        logger.info("Rebuilding index: deleting %s existing chunks.", existing)
        store.delete_collection()
        store = get_vectorstore()

    pages = load_pdf(pdf_path)
    chunks = split_documents(pages)
    if not chunks:
        raise ValueError(
            "No extractable text found in the PDF. It may be a scanned image; "
            "run OCR on it first."
        )

    # Google's free tier caps embedding at 100 requests per minute and each
    # chunk is one request, so batches are sized below that ceiling with a
    # pause between them. Without this, any document over ~100 chunks fails
    # part-way through with a 429.
    batch_size = max(1, s.embed_batch_size)
    batches = [chunks[i : i + batch_size] for i in range(0, len(chunks), batch_size)]
    throttle = s.embedding_provider == "google" and len(batches) > 1

    if throttle:
        eta = (len(batches) - 1) * s.embed_pause_seconds // 60
        logger.info(
            "Indexing %s chunks in %s batches. Pausing %ss between batches to "
            "respect the free-tier rate limit (~%s min total).",
            len(chunks), len(batches), s.embed_pause_seconds, max(1, eta),
        )

    done = 0
    for i, batch in enumerate(batches):
        _add_with_retry(store, batch)
        done += len(batch)
        logger.info("Embedded %s/%s chunks", done, len(chunks))
        if throttle and i < len(batches) - 1:
            logger.info("Waiting %ss for the rate-limit window to reset...",
                        s.embed_pause_seconds)
            time.sleep(s.embed_pause_seconds)

    return {
        "status": "ingested",
        "source": Path(pdf_path).name,
        "pages": len(pages),
        "chunks": len(chunks),
        "chunk_size": s.chunk_size,
        "chunk_overlap": s.chunk_overlap,
        "embedding_model": (
            s.hf_embedding_model
            if s.embedding_provider == "huggingface"
            else s.embedding_model
        ),
    }


def ensure_index() -> dict:
    """Called on API startup: build the index only if it is empty."""
    return ingest_pdf(force=False)
