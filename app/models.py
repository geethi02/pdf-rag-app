"""Factories for the chat model and the embedding model.

Keeping provider selection in one place means the rest of the codebase never
imports a vendor SDK directly — swapping Gemini for GPT is a one-line change in
`.env`.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.config import get_settings

logger = logging.getLogger(__name__)


def _export_provider_keys() -> None:
    """Some SDKs only read credentials from the process environment."""
    s = get_settings()
    if s.google_api_key:
        os.environ.setdefault("GOOGLE_API_KEY", s.google_api_key)
    if s.openai_api_key:
        os.environ.setdefault("OPENAI_API_KEY", s.openai_api_key)
    if s.langchain_tracing_v2 and s.langchain_api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = s.langchain_api_key
        os.environ["LANGCHAIN_PROJECT"] = s.langchain_project


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    """Return the chat model used for answer generation."""
    s = get_settings()
    _export_provider_keys()

    if s.llm_provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not s.google_api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is missing. Add it to your .env file "
                "(get one free at https://aistudio.google.com/apikey)."
            )
        logger.info("Chat model: Google %s", s.chat_model)
        return ChatGoogleGenerativeAI(
            model=s.chat_model,
            temperature=s.temperature,
            max_output_tokens=s.max_output_tokens,
        )

    from langchain_openai import ChatOpenAI

    if not s.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")
    logger.info("Chat model: OpenAI %s", s.chat_model)
    return ChatOpenAI(
        model=s.chat_model,
        temperature=s.temperature,
        max_tokens=s.max_output_tokens,
    )


def _build_gemini_embeddings(model: str, dimensions: int) -> Embeddings:
    """Gemini embeddings with asymmetric task types.

    `gemini-embedding-001` produces better retrieval when it knows whether it
    is embedding a stored passage or a search query: documents and questions
    are then projected into complementary regions of the space rather than
    being treated identically. LangChain's Chroma wrapper calls
    `embed_documents` / `embed_query` with no extra arguments, so the defaults
    are baked in here via a subclass.
    """
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    class GeminiEmbeddings(GoogleGenerativeAIEmbeddings):
        dimensions: int = 768

        def embed_documents(self, texts: list[str], **kwargs) -> list[list[float]]:
            kwargs.setdefault("task_type", "RETRIEVAL_DOCUMENT")
            kwargs.setdefault("output_dimensionality", self.dimensions)
            return super().embed_documents(texts, **kwargs)

        def embed_query(self, text: str, **kwargs) -> list[float]:
            kwargs.setdefault("task_type", "RETRIEVAL_QUERY")
            kwargs.setdefault("output_dimensionality", self.dimensions)
            return super().embed_query(text, **kwargs)

    return GeminiEmbeddings(model=model, dimensions=dimensions)


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Return the embedding model used for indexing and querying.

    The *same* model must be used for both, otherwise the vectors live in
    different spaces and similarity search returns noise.
    """
    s = get_settings()
    _export_provider_keys()

    if s.embedding_provider == "google":
        if not s.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY is missing. Add it to your .env file.")
        logger.info(
            "Embeddings: Google %s (%s dims)", s.embedding_model, s.embedding_dimensions
        )
        return _build_gemini_embeddings(s.embedding_model, s.embedding_dimensions)

    if s.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        if not s.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")
        logger.info("Embeddings: OpenAI %s", s.embedding_model)
        return OpenAIEmbeddings(model=s.embedding_model)

    # Local / offline option — no API key required.
    from langchain_huggingface import HuggingFaceEmbeddings

    logger.info("Embeddings: HuggingFace %s (local)", s.hf_embedding_model)
    return HuggingFaceEmbeddings(
        model_name=s.hf_embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )
