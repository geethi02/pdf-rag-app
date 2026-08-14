"""FastAPI application.

Run with:  uvicorn app.main:app --reload
Docs at :  http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app import cache
from app.config import get_settings
from app.graph import build_graph, run_rag
from app.ingest import count_documents, ensure_index, ingest_pdf
from app.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    IngestResponse,
    Source,
)

settings = get_settings()
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Index the PDF (if needed) and compile the graph before serving traffic."""
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    try:
        result = ensure_index()
        logger.info("Index ready: %s", result)
        build_graph()
    except Exception as exc:  # keep the server up so /health can explain itself
        logger.error("Startup indexing failed: %s", exc)
    yield
    logger.info("Shutting down")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "A PDF-based Retrieval-Augmented Generation service. Ask a question and "
        "get an answer grounded in the indexed PDF, with page-level source "
        "references."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Core endpoint
# --------------------------------------------------------------------------- #
@app.post("/ask", response_model=AskResponse, tags=["RAG"])
def ask(payload: AskRequest) -> AskResponse:
    """Answer a question using content retrieved from the indexed PDF."""
    started = time.perf_counter()
    s = get_settings()
    top_k = payload.top_k or s.top_k

    key = cache.make_key(payload.question, top_k)
    hit = cache.get(key)
    if hit is not None:
        logger.info("Cache hit for %r", payload.question)
        return AskResponse(
            **{**hit, "cached": True,
               "latency_ms": int((time.perf_counter() - started) * 1000)}
        )

    if count_documents() == 0:
        raise HTTPException(
            status_code=503,
            detail="No document indexed yet. POST /ingest or check PDF_PATH.",
        )

    try:
        state = run_rag(payload.question, top_k=top_k)
    except Exception as exc:
        logger.exception("RAG pipeline failed")
        raise HTTPException(status_code=500, detail=f"RAG pipeline error: {exc}") from exc

    sources = [
        Source(
            page=int(doc.metadata.get("page", 0)),
            chunk_id=str(doc.metadata.get("chunk_id", "unknown")),
            source=str(doc.metadata.get("source", "unknown")),
            snippet=doc.page_content[:300].strip(),
            score=doc.metadata.get("rerank_score")
            or doc.metadata.get("fusion_score")
            or doc.metadata.get("similarity"),
        )
        for doc in state.get("documents", [])
    ]

    body = {
        "answer": state.get("answer", ""),
        "sources": [src.model_dump() for src in sources],
        "question": payload.question,
        "used_web_fallback": bool(state.get("used_web_fallback", False)),
        "steps": state.get("steps", []),
    }
    cache.set(key, body)

    return AskResponse(
        **body,
        cached=False,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )


# --------------------------------------------------------------------------- #
# Supporting endpoints
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["Ops"])
def health() -> HealthResponse:
    s = get_settings()
    return HealthResponse(
        status="ok",
        version=s.app_version,
        indexed_chunks=count_documents(),
        llm_provider=s.llm_provider,
        chat_model=s.chat_model,
        embedding_model=(
            s.hf_embedding_model
            if s.embedding_provider == "huggingface"
            else s.embedding_model
        ),
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Ops"])
def ingest(file: UploadFile | None = File(default=None), force: bool = False):
    """Index a PDF. Upload one, or omit the file to (re)index PDF_PATH."""
    try:
        if file is not None:
            if not file.filename or not file.filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Only .pdf files are accepted.")
            tmp_dir = Path(tempfile.mkdtemp())
            tmp_path = tmp_dir / file.filename
            with tmp_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            detail = ingest_pdf(str(tmp_path), force=True)
        else:
            detail = ingest_pdf(force=force)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    cache.clear()
    return IngestResponse(status=detail.get("status", "ok"), detail=detail)


@app.get("/cache/stats", tags=["Ops"])
def cache_stats():
    return cache.stats()


@app.delete("/cache", tags=["Ops"])
def cache_clear():
    return {"cleared_entries": cache.clear()}
