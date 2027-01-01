
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ==========================================
# BASE RAG SCHEMA
# ==========================================

class RAGBaseSchema(BaseModel):
    """Base configuration shared by RAG schemas."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


# ==========================================
# RETRIEVAL REQUEST
# ==========================================

class RetrievalRequest(RAGBaseSchema):
    """Represents a document retrieval request."""

    query: str = Field(
        ...,
        min_length=1,
        description="User query used to retrieve relevant documents.",
    )

    top_k: int | None = Field(
        default=None,
        ge=1,
        description="Maximum number of documents to retrieve.",
    )

    score_threshold: float | None = Field(
        default=None,
        ge=0,
        description="Optional maximum distance or score threshold.",
    )

    filters: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional metadata filters.",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Query cannot be empty.")

        return value


# ==========================================
# RETRIEVED DOCUMENT RESULT
# ==========================================

class RetrievedDocumentSchema(RAGBaseSchema):
    """Represents one retrieved document and its relevance information."""

    document_id: str | None = None

    content: str = Field(
        ...,
        min_length=1,
        description="Retrieved document or chunk content.",
    )

    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata associated with the retrieved document.",
    )

    score: float | None = Field(
        default=None,
        description="Retrieval score or distance returned by the retriever.",
    )

    rank: int = Field(
        ...,
        ge=1,
        description="One-based retrieval position.",
    )


# ==========================================
# RETRIEVAL RESPONSE
# ==========================================

class RetrievalResponseSchema(RAGBaseSchema):
    """Represents the result of a retrieval operation."""

    query: str

    documents: list[RetrievedDocumentSchema] = Field(
        default_factory=list,
    )

    total_results: int = Field(
        default=0,
        ge=0,
    )

    metadata: dict[str, Any] = Field(
        default_factory=dict,
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )


# ==========================================
# GENERATION REQUEST
# ==========================================

class GenerationRequest(RAGBaseSchema):
    """Represents an LLM answer-generation request."""

    question: str = Field(
        ...,
        min_length=1,
        description="Question that the LLM must answer.",
    )

    context: str = Field(
        default="",
        description="Retrieved context supplied to the LLM.",
    )

    system_prompt: str | None = Field(
        default=None,
        description="Optional custom system prompt.",
    )

    max_tokens: int | None = Field(
        default=None,
        ge=1,
        description="Maximum tokens allowed in the generated response.",
    )

    temperature: float | None = Field(
        default=None,
        ge=0,
        le=2,
        description="LLM generation temperature.",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value


# ==========================================
# GENERATION RESPONSE
# ==========================================

class GenerationResponseSchema(RAGBaseSchema):
    """Represents the output produced by the LLM."""

    question: str

    answer: str

    model: str | None = None

    provider: str | None = None

    prompt_tokens: int | None = Field(
        default=None,
        ge=0,
    )

    completion_tokens: int | None = Field(
        default=None,
        ge=0,
    )

    total_tokens: int | None = Field(
        default=None,
        ge=0,
    )

    metadata: dict[str, Any] = Field(
        default_factory=dict,
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )


# ==========================================
# COMPLETE RAG REQUEST
# ==========================================

class RAGRequest(RAGBaseSchema):
    """Represents a complete RAG query request."""

    question: str = Field(
        ...,
        min_length=1,
        description="User question.",
    )

    strategy: str | None = Field(
        default=None,
        description="RAG strategy, such as standard, hybrid, or graph.",
    )

    top_k: int | None = Field(
        default=None,
        ge=1,
    )

    filters: dict[str, Any] = Field(
        default_factory=dict,
    )

    include_sources: bool = True

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value

    @field_validator("strategy")
    @classmethod
    def normalize_strategy(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip().lower()

            if not value:
                raise ValueError("Strategy cannot be empty.")

        return value


# ==========================================
# COMPLETE RAG RESPONSE
# ==========================================

class RAGResponse(RAGBaseSchema):
    """Represents the final response returned by the RAG pipeline."""

    question: str

    answer: str

    strategy: str

    sources: list[RetrievedDocumentSchema] = Field(
        default_factory=list,
    )

    total_sources: int = Field(
        default=0,
        ge=0,
    )

    model: str | None = None

    provider: str | None = None

    metadata: dict[str, Any] = Field(
        default_factory=dict,
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )
