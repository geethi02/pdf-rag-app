"""Request and response models. These also generate the OpenAPI docs at /docs."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Natural-language question about the indexed PDF.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Number of chunks to pass to the LLM. Defaults to TOP_K.",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [{"question": "What is Retrieval-Augmented Generation?"}]
        }
    }


class Source(BaseModel):
    page: int = Field(..., description="1-indexed page number in the source PDF.")
    chunk_id: str = Field(..., description="Stable identifier of the retrieved chunk.")
    source: str = Field(..., description="File name of the source document.")
    snippet: str = Field(..., description="First ~300 characters of the chunk.")
    score: float | None = Field(
        default=None, description="Relevance score (fusion or rerank score)."
    )


class AskResponse(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    question: str
    cached: bool = False
    used_web_fallback: bool = False
    latency_ms: int = 0
    steps: list[str] = Field(
        default_factory=list, description="LangGraph nodes executed, in order."
    )


class IngestResponse(BaseModel):
    status: str
    detail: dict


class HealthResponse(BaseModel):
    status: str
    version: str
    indexed_chunks: int
    llm_provider: str
    chat_model: str
    embedding_model: str


class ErrorResponse(BaseModel):
    detail: str
