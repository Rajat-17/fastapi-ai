
"""
Standard RAG strategy.

Coordinates the query pipeline and converts its result
into the public RAGResponse schema.
"""

import logging
from typing import Any

from src.rag.generation.response_generator import ResponseGenerator
from src.rag.pipelines.query_pipeline import (
    QueryPipeline,
    QueryPipelineError,
)
from src.rag.retrievers.document_retriever import DocumentRetriever
from src.rag.schemas import RAGRequest, RAGResponse


logger = logging.getLogger(__name__)


class RAGStrategyError(Exception):
    """Base exception for RAG strategy errors."""


class RAGStrategyConfigurationError(RAGStrategyError):
    """Raised when strategy configuration is invalid."""


class RAGStrategyExecutionError(RAGStrategyError):
    """Raised when strategy execution fails."""


class InvalidRAGQuestionError(RAGStrategyError):
    """Raised when the user question is invalid."""


class StandardRAGStrategy:
    """
    Standard retrieval-augmented generation strategy.

    Document retrieval and answer generation are coordinated
    by QueryPipeline.
    """

    STRATEGY_NAME = "standard"

    def __init__(
        self,
        document_retriever: DocumentRetriever,
        response_generator: ResponseGenerator,
        top_k: int | None = None,
    ) -> None:

        if not isinstance(document_retriever, DocumentRetriever):
            raise RAGStrategyConfigurationError(
                "A valid DocumentRetriever instance is required."
            )

        if not isinstance(response_generator, ResponseGenerator):
            raise RAGStrategyConfigurationError(
                "A valid ResponseGenerator instance is required."
            )

        self._validate_top_k(top_k)

        self.document_retriever = document_retriever
        self.response_generator = response_generator
        self.top_k = top_k

        self.query_pipeline = QueryPipeline(
            document_retriever=document_retriever,
            response_generator=response_generator,
        )

        logger.info("Standard RAG strategy initialized.")

    # ======================================================
    # EXECUTE
    # ======================================================

    def execute(
        self,
        question: str,
        top_k: int | None = None,
        include_sources: bool = True,
    ) -> RAGResponse:
        """Execute a standard RAG query."""

        clean_question = self._validate_question(question)

        effective_top_k = (
            self.top_k if top_k is None else top_k
        )

        self._validate_top_k(effective_top_k)

        if not isinstance(include_sources, bool):
            raise RAGStrategyConfigurationError(
                "include_sources must be a boolean."
            )

        try:
            query_result = self.query_pipeline.execute(
                question=clean_question,
                top_k=effective_top_k,
                include_sources=include_sources,
            )

            return self._build_response(
                query_result=query_result,
                include_sources=include_sources,
            )

        except QueryPipelineError as exc:
            logger.exception("Standard RAG query failed.")

            raise RAGStrategyExecutionError(
                "Failed to execute standard RAG strategy."
            ) from exc

        except Exception as exc:
            logger.exception("Unexpected Standard RAG failure.")

            raise RAGStrategyExecutionError(
                "Unexpected error during standard RAG execution."
            ) from exc

    # ======================================================
    # EXECUTE FROM REQUEST
    # ======================================================

    def execute_from_request(
        self,
        request: RAGRequest,
    ) -> RAGResponse:
        """Execute the strategy from a validated RAGRequest."""

        if not isinstance(request, RAGRequest):
            raise RAGStrategyConfigurationError(
                "request must be a RAGRequest instance."
            )

        if request.strategy not in (None, self.STRATEGY_NAME):
            raise RAGStrategyConfigurationError(
                f"Unsupported strategy for this instance: "
                f"{request.strategy}"
            )

        if request.filters:
            raise RAGStrategyConfigurationError(
                "Metadata filters are not supported by the current "
                "Standard RAG retriever."
            )

        return self.execute(
            question=request.question,
            top_k=request.top_k,
            include_sources=request.include_sources,
        )

    # ======================================================
    # RESPONSE MAPPING
    # ======================================================

    @staticmethod
    def _build_response(
        query_result: Any,
        include_sources: bool,
    ) -> RAGResponse:
        """Convert QueryPipelineResult into RAGResponse."""

        sources: list[dict[str, Any]] = []

        if include_sources:
            for index, source in enumerate(
                query_result.sources,
                start=1,
            ):
                if not isinstance(source, dict):
                    logger.warning(
                        "Skipping invalid source at position %d.",
                        index,
                    )
                    continue

                content = source.get("content")

                if not isinstance(content, str) or not content.strip():
                    continue

                metadata = source.get("metadata", {})

                if not isinstance(metadata, dict):
                    metadata = {}

                score = source.get("score")

                if score is not None:
                    try:
                        score = float(score)
                    except (TypeError, ValueError):
                        score = None

                rank = source.get("rank", index)

                if (
                    isinstance(rank, bool)
                    or not isinstance(rank, int)
                    or rank < 1
                ):
                    rank = index

                document_id = source.get("document_id")

                sources.append({
                    "document_id": (
                        str(document_id)
                        if document_id is not None
                        else None
                    ),
                    "content": content,
                    "metadata": metadata,
                    "score": score,
                    "rank": rank,
                })

        return RAGResponse(
            question=query_result.question,
            answer=query_result.answer,
            strategy=StandardRAGStrategy.STRATEGY_NAME,
            sources=sources,
            total_sources=query_result.total_sources,
            metadata={
                **query_result.metadata,
                "retrieval_scores": query_result.retrieval_scores,
                "total_retrieved_sources": query_result.total_sources,
                "include_sources": include_sources,
            },
        )

    # ======================================================
    # VALIDATION
    # ======================================================

    @staticmethod
    def _validate_question(question: str) -> str:
        """Validate and normalize the user question."""

        if not isinstance(question, str):
            raise InvalidRAGQuestionError(
                "Question must be a string."
            )

        clean_question = question.strip()

        if not clean_question:
            raise InvalidRAGQuestionError(
                "Question cannot be empty."
            )

        return clean_question

    @staticmethod
    def _validate_top_k(top_k: int | None) -> None:
        """Validate the optional Top-K value."""

        if top_k is None:
            return

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise RAGStrategyConfigurationError(
                "top_k must be a positive integer or None."
            )
