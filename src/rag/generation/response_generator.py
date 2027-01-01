
"""
Response generator.

Builds prompts and generates answers using an existing
RetrievalResponse. It never performs document retrieval.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from src.rag.generation.llm_factory import LLMFactory
from src.rag.generation.prompt_manager import (
    PromptManager,
    PromptManagerError,
)
from src.rag.retrievers.document_retriever import RetrievalResponse


logger = logging.getLogger(__name__)


# ==========================================================
# EXCEPTIONS
# ==========================================================

class ResponseGeneratorError(Exception):
    """Base exception for response generation errors."""


class InvalidQuestionError(ResponseGeneratorError):
    """Raised when the question is invalid."""


class InvalidRetrievalResponseError(ResponseGeneratorError):
    """Raised when retrieval response is invalid."""


class PromptGenerationError(ResponseGeneratorError):
    """Raised when prompt construction fails."""


class LLMGenerationError(ResponseGeneratorError):
    """Raised when LLM generation fails."""


# ==========================================================
# RESPONSE MODEL
# ==========================================================

@dataclass
class GeneratedResponse:
    """Represents the generated RAG response."""

    question: str
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    retrieval_scores: list[float] = field(default_factory=list)
    total_sources: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


# ==========================================================
# RESPONSE GENERATOR
# ==========================================================

class ResponseGenerator:
    """
    Generates an answer using documents already retrieved.

    This class owns prompt construction and LLM invocation.
    It does not own document retrieval.
    """

    def __init__(
        self,
        prompt_manager: PromptManager | None = None,
        llm: BaseChatModel | None = None,
    ) -> None:

        self.prompt_manager = (
            prompt_manager
            if prompt_manager is not None
            else PromptManager()
        )

        self.llm = llm

        logger.info("ResponseGenerator initialized.")

    # ======================================================
    # LLM INITIALIZATION
    # ======================================================

    def _get_llm(self) -> BaseChatModel:
        """Return the injected LLM or initialize it through LLMFactory."""

        if self.llm is not None:
            return self.llm

        try:
            self.llm = LLMFactory.create_model()
            return self.llm

        except Exception as exc:
            logger.exception("LLM initialization failed.")

            raise LLMGenerationError(
                "Unable to initialize the configured LLM."
            ) from exc

    # ======================================================
    # SOURCE EXTRACTION
    # ======================================================

    @staticmethod
    def _extract_sources(
        retrieval_response: RetrievalResponse,
    ) -> tuple[list[dict[str, Any]], list[float]]:
        """
        Extract source content, metadata and retrieval scores.

        The source dictionaries are compatible with the
        RetrievedDocumentSchema used by RAGResponse.
        """

        sources: list[dict[str, Any]] = []
        scores: list[float] = []

        for rank, result in enumerate(
            retrieval_response.results,
            start=1,
        ):
            document = result.document
            metadata = dict(document.metadata or {})
            score = float(result.score)

            source_name = metadata.get(
                "source",
                metadata.get(
                    "file_name",
                    metadata.get("file_path", "Unknown"),
                ),
            )

            document_id = metadata.get("document_id")

            sources.append(
                {
                    "document_id": (
                        str(document_id)
                        if document_id is not None
                        else None
                    ),
                    "content": document.page_content,
                    "metadata": {
                        **metadata,
                        "source": source_name,
                    },
                    "score": score,
                    "rank": rank,
                }
            )

            scores.append(score)

        return sources, scores

    # ======================================================
    # GENERATE RESPONSE
    # ======================================================

    def generate(
        self,
        question: str,
        retrieval_response: RetrievalResponse,
    ) -> GeneratedResponse:
        """
        Generate an answer from an existing retrieval response.

        No additional vector search is performed.
        """

        if not isinstance(question, str) or not question.strip():
            raise InvalidQuestionError(
                "User question cannot be empty."
            )

        if not isinstance(retrieval_response, RetrievalResponse):
            raise InvalidRetrievalResponseError(
                "A valid RetrievalResponse instance is required."
            )

        clean_question = question.strip()

        if not retrieval_response.results:
            return GeneratedResponse(
                question=clean_question,
                answer=(
                    "I could not find relevant information in the "
                    "available documents to answer your question."
                ),
                metadata={
                    "retrieval_count": 0,
                    "generation_skipped": True,
                },
            )

        # Step 1: Extract the sources and their scores.
        sources, scores = self._extract_sources(
            retrieval_response
        )

        # Step 2: Build prompt from retrieved documents.
        try:
            prompt = self.prompt_manager.build_prompt(
                question=clean_question,
                documents=retrieval_response.documents,
            )

        except PromptManagerError as exc:
            logger.exception("Prompt construction failed.")

            raise PromptGenerationError(
                "Unable to construct the RAG prompt."
            ) from exc

        except Exception as exc:
            logger.exception(
                "Unexpected prompt construction failure."
            )

            raise PromptGenerationError(
                "An unexpected error occurred while building the prompt."
            ) from exc

        # Step 3: Invoke the LLM.
        try:
            llm = self._get_llm()
            llm_response = llm.invoke(prompt)

            answer = getattr(
                llm_response,
                "content",
                None,
            )

            if isinstance(answer, list):
                answer = "\n".join(
                    item if isinstance(item, str) else str(item)
                    for item in answer
                )

            if not isinstance(answer, str) or not answer.strip():
                raise LLMGenerationError(
                    "The LLM returned an empty response."
                )

        except LLMGenerationError:
            raise

        except Exception as exc:
            logger.exception("LLM response generation failed.")

            raise LLMGenerationError(
                "The LLM failed to generate an answer."
            ) from exc

        logger.info(
            "Response generated successfully. Sources: %d",
            len(sources),
        )

        # Step 4: Return answer and complete source information.
        return GeneratedResponse(
            question=clean_question,
            answer=answer.strip(),
            sources=sources,
            retrieval_scores=scores,
            total_sources=len(sources),
            metadata={
                "retrieval_count": retrieval_response.total_results,
                "generation_skipped": False,
            },
        )

    # ======================================================
    # CONVENIENCE METHOD
    # ======================================================

    def generate_answer(
        self,
        question: str,
        retrieval_response: RetrievalResponse,
    ) -> str:
        """Generate an answer and return only its text."""

        response = self.generate(
            question=question,
            retrieval_response=retrieval_response,
        )

        return response.answer
