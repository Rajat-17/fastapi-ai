
import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document

from src.rag.retrievers.vector_store import (
    VectorStoreManager,
    VectorStoreError,
    VectorStoreNotInitializedError,
)
from src.utils.setting import settings


logger = logging.getLogger(__name__)


# ==========================================
# CUSTOM EXCEPTIONS
# ==========================================

class DocumentRetrieverError(Exception):
    """Base exception for document retrieval operations."""


class InvalidRetrievalConfigurationError(DocumentRetrieverError):
    """Raised when retrieval configuration is invalid."""


class InvalidRetrievalQueryError(DocumentRetrieverError):
    """Raised when a search query is invalid."""


class DocumentRetrievalError(DocumentRetrieverError):
    """Raised when document retrieval fails."""


# ==========================================
# RETRIEVAL RESULT MODELS
# ==========================================

@dataclass
class RetrievalResult:
    """
    Represents one retrieved document and its FAISS distance score.

    Lower L2 distance generally indicates a closer vector match.
    The score is not a probability or percentage.
    """

    document: Document
    score: float

    @property
    def content(self) -> str:
        """Return the retrieved document text."""
        return self.document.page_content

    @property
    def metadata(self) -> dict[str, Any]:
        """Return the document metadata."""
        return self.document.metadata


@dataclass
class RetrievalResponse:
    """Represents the complete response from a retrieval operation."""

    query: str
    results: list[RetrievalResult]
    total_results: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def documents(self) -> list[Document]:
        """Return retrieved documents without their scores."""
        return [result.document for result in self.results]

    @property
    def contents(self) -> list[str]:
        """Return the text content of retrieved documents."""
        return [result.content for result in self.results]


# ==========================================
# DOCUMENT RETRIEVER
# ==========================================

class DocumentRetriever:
    """
    High-level document retrieval service.

    Responsibilities:
        - Retrieve the top-K relevant document chunks.
        - Include FAISS distance scores.
        - Optionally filter results by distance threshold.
        - Return structured retrieval responses.
        - Read default configuration from application settings.
    """

    DEFAULT_TOP_K = settings.RAG_TOP_K

    # A threshold of 0.0 is treated as disabled because FAISS L2
    # distance is normally greater than zero for non-identical vectors.
    DEFAULT_SCORE_THRESHOLD = (
        settings.RAG_SCORE_THRESHOLD
        if settings.RAG_SCORE_THRESHOLD > 0
        else None
    )

    def __init__(
        self,
        vector_store_manager: VectorStoreManager,
        top_k: int | None = None,
        score_threshold: float | None = DEFAULT_SCORE_THRESHOLD,
    ) -> None:
        if not isinstance(vector_store_manager, VectorStoreManager):
            raise InvalidRetrievalConfigurationError(
                "A valid VectorStoreManager instance is required."
            )

        selected_top_k = (
            top_k if top_k is not None else self.DEFAULT_TOP_K
        )
        self._validate_top_k(selected_top_k)

        if score_threshold is not None:
            self._validate_score_threshold(score_threshold)

            # Treat zero as disabled rather than exact-match-only filtering.
            if score_threshold == 0:
                score_threshold = None

        self.vector_store_manager = vector_store_manager
        self.top_k = selected_top_k
        self.score_threshold = (
            float(score_threshold)
            if score_threshold is not None
            else None
        )

        logger.info(
            "Document retriever initialized. Top-K: %d, "
            "Score threshold: %s",
            self.top_k,
            self.score_threshold,
        )

    # ==========================================
    # PUBLIC RETRIEVAL METHOD
    # ==========================================

    def retrieve(
        self,
        query: str,
        k: int | None = None,
    ) -> RetrievalResponse:
        """
        Retrieve relevant document chunks for a query.

        Args:
            query: User search query.
            k: Optional override for the number of results.

        Returns:
            Structured RetrievalResponse.
        """

        self._validate_query(query)

        selected_k = k if k is not None else self.top_k
        self._validate_top_k(selected_k)

        normalized_query = query.strip()

        try:
            search_results = (
                self.vector_store_manager.similarity_search_with_score(
                    query=normalized_query,
                    k=selected_k,
                )
            )

            retrieval_results = [
                RetrievalResult(
                    document=document,
                    score=float(score),
                )
                for document, score in search_results
            ]

            filtered_results = self._filter_by_score(
                retrieval_results
            )

            response = RetrievalResponse(
                query=normalized_query,
                results=filtered_results,
                total_results=len(filtered_results),
                metadata={
                    "requested_k": selected_k,
                    "score_filter_enabled": (
                        self.score_threshold is not None
                    ),
                    "score_threshold": self.score_threshold,
                    "retrieval_method": "similarity_search_with_score",
                },
            )

            logger.info(
                "Retrieved %d of %d candidate documents.",
                response.total_results,
                len(retrieval_results),
            )

            return response

        except VectorStoreNotInitializedError:
            logger.exception(
                "Cannot retrieve documents because the vector store "
                "is not initialized."
            )
            raise

        except VectorStoreError as exc:
            logger.exception("Vector store retrieval operation failed.")

            raise DocumentRetrievalError(
                "Unable to retrieve relevant documents."
            ) from exc

        except Exception as exc:
            logger.exception("Unexpected document retrieval failure.")

            raise DocumentRetrievalError(
                "An unexpected error occurred during document retrieval."
            ) from exc

    # ==========================================
    # RETRIEVE DOCUMENTS ONLY
    # ==========================================

    def retrieve_documents(
        self,
        query: str,
        k: int | None = None,
    ) -> list[Document]:
        """Retrieve document chunks without exposing their scores."""

        response = self.retrieve(query=query, k=k)
        return response.documents

    # ==========================================
    # RETRIEVE WITH SCORES
    # ==========================================

    def retrieve_with_scores(
        self,
        query: str,
        k: int | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve document chunks with their distance scores."""

        response = self.retrieve(query=query, k=k)
        return response.results

    # ==========================================
    # SCORE FILTERING
    # ==========================================

    def _filter_by_score(
        self,
        results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """
        Filter results using the configured maximum distance.

        Filtering is disabled when score_threshold is None.
        """

        if self.score_threshold is None:
            return results

        filtered_results = [
            result
            for result in results
            if result.score <= self.score_threshold
        ]

        logger.info(
            "Score filtering retained %d of %d documents.",
            len(filtered_results),
            len(results),
        )

        return filtered_results

    # ==========================================
    # VALIDATION
    # ==========================================

    @staticmethod
    def _validate_query(query: str) -> None:
        """Validate the user search query."""

        if not isinstance(query, str):
            raise InvalidRetrievalQueryError(
                "Search query must be a string."
            )

        if not query.strip():
            raise InvalidRetrievalQueryError(
                "Search query cannot be empty."
            )

    @staticmethod
    def _validate_top_k(k: int) -> None:
        """Validate the number of search results."""

        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise InvalidRetrievalConfigurationError(
                "Top-K must be a positive integer."
            )

    @staticmethod
    def _validate_score_threshold(
        score_threshold: float,
    ) -> None:
        """Validate the maximum allowed retrieval distance."""

        if (
            isinstance(score_threshold, bool)
            or not isinstance(score_threshold, (int, float))
            or score_threshold < 0
        ):
            raise InvalidRetrievalConfigurationError(
                "Score threshold must be a non-negative number."
            )

    # ==========================================
    # UPDATE RETRIEVAL CONFIGURATION
    # ==========================================

    def update_top_k(self, top_k: int) -> None:
        """Update the default number of documents to retrieve."""

        self._validate_top_k(top_k)
        self.top_k = top_k

        logger.info(
            "Document retriever Top-K updated to %d.",
            self.top_k,
        )

    def update_score_threshold(
        self,
        score_threshold: float | None,
    ) -> None:
        """
        Update or disable distance-based filtering.

        Pass None or 0.0 to disable filtering.
        """

        if score_threshold is not None:
            self._validate_score_threshold(score_threshold)

            if score_threshold == 0:
                score_threshold = None

        self.score_threshold = (
            float(score_threshold)
            if score_threshold is not None
            else None
        )

        logger.info(
            "Document retriever score threshold updated to %s.",
            self.score_threshold,
        )
