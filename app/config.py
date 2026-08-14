"""Application configuration.

Every knob in this project is driven from environment variables (loaded from a
`.env` file when present) so the same code runs unchanged locally, in Docker or
in CI.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------ app
    app_name: str = "PDF RAG API"
    app_version: str = "1.0.0"
    log_level: str = "INFO"

    # ------------------------------------------------------------- providers
    # "google"  -> Gemini  (free tier, recommended default)
    # "openai"  -> GPT     (requires a paid key)
    llm_provider: Literal["google", "openai"] = "google"
    embedding_provider: Literal["google", "openai", "huggingface"] = "google"

    google_api_key: str | None = None
    openai_api_key: str | None = None

    chat_model: str = "gemini-3.5-flash"
    embedding_model: str = "models/gemini-embedding-001"
    hf_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    temperature: float = 0.0
    max_output_tokens: int = 1024

    # gemini-embedding-001 outputs 3072 dims by default. Matryoshka
    # Representation Learning lets us truncate to 768 with minimal quality
    # loss, which keeps the Chroma index 4x smaller and searches faster.
    embedding_dimensions: int = 768

    # Google's free tier allows 100 embed requests per minute, and every chunk
    # counts as one request. Batches are kept under that ceiling with a pause
    # between them so a long document indexes without tripping a 429.
    embed_batch_size: int = 50
    embed_pause_seconds: int = 62

    # ------------------------------------------------------------- documents
    pdf_path: str = "data/rag_survey.pdf"
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # ---------------------------------------------------------- vector store
    persist_directory: str = "storage/chroma"
    collection_name: str = "pdf_rag"

    # ------------------------------------------------------------- retrieval
    top_k: int = Field(default=4, description="Chunks passed to the LLM.")
    fetch_k: int = Field(default=12, description="Candidates pulled before reranking.")
    use_hybrid_search: bool = True          # BM25 + dense vectors
    reranker_enabled: bool = False          # needs sentence-transformers
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ----------------------------------------------------------------- cache
    cache_enabled: bool = True
    cache_max_size: int = 256
    cache_ttl_seconds: int = 3600

    # ------------------------------------------------------------ web search
    # Off by default: the assignment asks for answers grounded in the PDF.
    enable_web_fallback: bool = False
    web_results: int = 3

    # ------------------------------------------------- LangSmith (tracing)
    langchain_tracing_v2: bool = False
    langchain_api_key: str | None = None
    langchain_project: str = "pdf-rag-app"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings instance (read once per process)."""
    return Settings()
