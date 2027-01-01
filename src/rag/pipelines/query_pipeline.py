
"""
RAG query pipeline.

Coordinates document retrieval and response generation.
Retrieval is performed exactly once and the same retrieval
response is passed to ResponseGenerator.
"""

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from src.rag.generation.response_generator import (
    GeneratedResponse,
    ResponseGenerator,
)
from src.rag.retrievers.document_retriever import (
    DocumentRetriever,
    RetrievalResponse,
)
from src.utils.setting import settings


logger = logging.getLogger(__name__)


class QueryPipelineError(Exception):
    """Base exception for query pipeline errors."""


class InvalidQueryError(QueryPipelineError):
    """Raised when the user query or parameters are invalid."""


class DocumentRetrievalError(QueryPipelineError):
    """Raised when document retrieval fails."""


class AnswerGenerationError(QueryPipelineError):
    """Raised when answer generation fails."""


class QueryPipelineExecutionError(QueryPipelineError):
    """Raised when an unexpected pipeline operation fails."""


@dataclass
class QueryPipelineResult:
    """Represents the final result of a RAG query."""

    question: str
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    total_sources: int = 0
    retrieval_scores: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a dictionary."""
        return asdict(self)


class QueryPipeline:
    """
    Executes document retrieval followed by answer generation.

    Retrieval ownership:
        DocumentRetriever

    Prompt and LLM ownership:
        ResponseGenerator
    """

    def __init__(
        self,
        document_retriever: DocumentRetriever,
        response_generator: ResponseGenerator,
    ) -> None:

        if not isinstance(document_retriever, DocumentRetriever):
            raise QueryPipelineError(
                "A valid DocumentRetriever instance is required."
            )

        if not isinstance(response_generator, ResponseGenerator):
            raise QueryPipelineError(
                "A valid ResponseGenerator instance is required."
            )

        self.document_retriever = document_retriever
        self.response_generator = response_generator

        logger.info("QueryPipeline initialized successfully.")

    # ======================================================
    # EXECUTE QUERY
    # ======================================================

    def execute(
        self,
        question: str,
        top_k: int | None = None,
        include_sources: bool = True,
    ) -> QueryPipelineResult:
        """Execute the complete RAG query workflow."""

        clean_question = self._validate_question(question)
        self._validate_top_k(top_k)

        if not isinstance(include_sources, bool):
            raise InvalidQueryError(
                "include_sources must be a boolean."
            )

        try:
            # Step 1: Retrieve documents once.
            retrieval_response = self._retrieve_documents(
                question=clean_question,
                top_k=top_k,
            )

            # Step 2: Do not call the LLM without retrieved context.
            if not retrieval_response.results:
                return self._build_empty_result(
                    question=clean_question,
                    retrieval_response=retrieval_response,
                )

            # Step 3: Generate using the existing retrieval response.
            generated_response = self._generate_answer(
                question=clean_question,
                retrieval_response=retrieval_response,
            )

            # Step 4: Build final result.
            return self._build_result(
                question=clean_question,
                generated_response=generated_response,
                include_sources=include_sources,
            )

        except QueryPipelineError:
            raise

        except Exception as exc:
            logger.exception("Unexpected query pipeline failure.")

            raise QueryPipelineExecutionError(
                "RAG query execution failed."
            ) from exc

    # ======================================================
    # RETRIEVAL
    # ======================================================

    def _retrieve_documents(
        self,
        question: str,
        top_k: int | None = None,
    ) -> RetrievalResponse:
        """Retrieve relevant documents exactly once."""

        try:
            if top_k is None:
                result = self.document_retriever.retrieve(
                    query=question
                )
            else:
                result = self.document_retriever.retrieve(
                    query=question,
                    k=top_k,
                )

            if not isinstance(result, RetrievalResponse):
                raise DocumentRetrievalError(
                    "DocumentRetriever returned an invalid response."
                )

            return result

        except DocumentRetrievalError:
            raise

        except Exception as exc:
            logger.exception("Document retrieval failed.")

            raise DocumentRetrievalError(
                "Unable to retrieve relevant documents."
            ) from exc

    # ======================================================
    # GENERATION
    # ======================================================

    def _generate_answer(
        self,
        question: str,
        retrieval_response: RetrievalResponse,
    ) -> GeneratedResponse:
        """Generate an answer from the already retrieved documents."""

        try:
            result = self.response_generator.generate(
                question=question,
                retrieval_response=retrieval_response,
            )

            if not isinstance(result, GeneratedResponse):
                raise AnswerGenerationError(
                    "ResponseGenerator returned an invalid response."
                )

            return result

        except AnswerGenerationError:
            raise

        except Exception as exc:
            logger.exception("Answer generation failed.")

            raise AnswerGenerationError(
                "Unable to generate an answer."
            ) from exc

    # ======================================================
    # EMPTY RETRIEVAL
    # ======================================================

    @staticmethod
    def _build_empty_result(
        question: str,
        retrieval_response: RetrievalResponse,
    ) -> QueryPipelineResult:
        """Return a safe response when retrieval finds no documents."""

        return QueryPipelineResult(
            question=question,
            answer=(
                "I could not find sufficient information in the "
                "available documents to answer your question."
            ),
            sources=[],
            total_sources=0,
            retrieval_scores=[],
            metadata={
                "strategy": settings.RAG_STRATEGY,
                "retrieval_count": retrieval_response.total_results,
                "answer_generated": False,
                "generation_skipped": True,
                "reason": "no_relevant_documents",
            },
        )

    # ======================================================
    # RESULT MAPPING
    # ======================================================

    @staticmethod
    def _build_result(
        question: str,
        generated_response: GeneratedResponse,
        include_sources: bool,
    ) -> QueryPipelineResult:
        """Map GeneratedResponse into QueryPipelineResult."""

        if not isinstance(generated_response.answer, str):
            raise QueryPipelineExecutionError(
                "Generated answer must be a string."
            )

        raw_sources = generated_response.sources or []
        raw_scores = generated_response.retrieval_scores or []

        if not isinstance(raw_sources, list):
            raise QueryPipelineExecutionError(
                "Generated sources must be a list."
            )

        if not isinstance(raw_scores, list):
            raise QueryPipelineExecutionError(
                "Retrieval scores must be a list."
            )

        try:
            retrieval_scores = [
                float(score) for score in raw_scores
            ]
        except (TypeError, ValueError) as exc:
            raise QueryPipelineExecutionError(
                "Invalid retrieval score returned by generator."
            ) from exc

        total_sources = generated_response.total_sources

        if (
            isinstance(total_sources, bool)
            or not isinstance(total_sources, int)
            or total_sources < 0
        ):
            raise QueryPipelineExecutionError(
                "Invalid total source count returned by generator."
            )

        return QueryPipelineResult(
            question=question,
            answer=generated_response.answer.strip(),
            sources=raw_sources if include_sources else [],
            total_sources=total_sources,
            retrieval_scores=retrieval_scores,
            metadata={
                **generated_response.metadata,
                "strategy": settings.RAG_STRATEGY,
                "answer_generated": True,
                "total_retrieved_sources": total_sources,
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
            raise InvalidQueryError(
                "Question must be a string."
            )

        clean_question = question.strip()

        if not clean_question:
            raise InvalidQueryError(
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
            raise InvalidQueryError(
                "top_k must be a positive integer."
            )
