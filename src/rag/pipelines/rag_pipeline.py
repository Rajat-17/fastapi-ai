
"""
Unified RAG pipeline.

Coordinates document indexing and question answering
through the indexing and query pipelines.
"""

import logging
from pathlib import Path
from typing import Sequence

from langchain_core.documents import Document

from src.rag.pipelines.indexing_pipeline import (
    IndexingPipeline,
    IndexingResult,
)
from src.rag.pipelines.query_pipeline import (
    QueryPipeline,
    QueryPipelineResult,
)


logger = logging.getLogger(__name__)


# ==========================================================
# EXCEPTIONS
# ==========================================================

class RAGPipelineError(Exception):
    """Base exception for unified RAG pipeline errors."""


class RAGPipelineConfigurationError(RAGPipelineError):
    """Raised when the RAG pipeline is incorrectly configured."""


class RAGPipelineExecutionError(RAGPipelineError):
    """Raised when a RAG pipeline operation fails."""


# ==========================================================
# RAG PIPELINE
# ==========================================================

class RAGPipeline:
    """
    Unified entry point for document indexing and querying.

    IndexingPipeline owns document ingestion and persistence.
    QueryPipeline owns retrieval and answer generation.
    """

    def __init__(
        self,
        indexing_pipeline: IndexingPipeline,
        query_pipeline: QueryPipeline,
    ) -> None:

        if not isinstance(indexing_pipeline, IndexingPipeline):
            raise RAGPipelineConfigurationError(
                "A valid IndexingPipeline instance is required."
            )

        if not isinstance(query_pipeline, QueryPipeline):
            raise RAGPipelineConfigurationError(
                "A valid QueryPipeline instance is required."
            )

        self.indexing_pipeline = indexing_pipeline
        self.query_pipeline = query_pipeline

        logger.info("RAGPipeline initialized successfully.")

    # ======================================================
    # INDEX FILE
    # ======================================================

    def index_file(
        self,
        file_path: str | Path,
        append: bool = False,
    ) -> IndexingResult:
        """Index one supported document file."""

        if not isinstance(append, bool):
            raise RAGPipelineConfigurationError(
                "append must be a boolean."
            )

        try:
            return self.indexing_pipeline.ingest_file(
                file_path=file_path,
                append=append,
            )

        except Exception as exc:
            logger.exception("RAG file indexing failed.")

            raise RAGPipelineExecutionError(
                f"Failed to index file: {file_path}"
            ) from exc

    # ======================================================
    # INDEX DIRECTORY
    # ======================================================

    def index_directory(
        self,
        directory_path: str | Path,
        recursive: bool = True,
        append: bool = False,
    ) -> IndexingResult:
        """Index supported documents inside a directory."""

        if not isinstance(recursive, bool):
            raise RAGPipelineConfigurationError(
                "recursive must be a boolean."
            )

        if not isinstance(append, bool):
            raise RAGPipelineConfigurationError(
                "append must be a boolean."
            )

        try:
            return self.indexing_pipeline.ingest_directory(
                directory_path=directory_path,
                recursive=recursive,
                append=append,
            )

        except Exception as exc:
            logger.exception("RAG directory indexing failed.")

            raise RAGPipelineExecutionError(
                f"Failed to index directory: {directory_path}"
            ) from exc

    # ======================================================
    # INDEX IN-MEMORY DOCUMENTS
    # ======================================================

    def index_documents(
        self,
        documents: Sequence[Document],
        append: bool = False,
    ) -> IndexingResult:
        """Index LangChain documents already loaded in memory."""

        if not isinstance(documents, Sequence):
            raise RAGPipelineConfigurationError(
                "Documents must be provided as a sequence."
            )

        if isinstance(documents, (str, bytes)) or not documents:
            raise RAGPipelineConfigurationError(
                "At least one LangChain Document is required."
            )

        if not isinstance(append, bool):
            raise RAGPipelineConfigurationError(
                "append must be a boolean."
            )

        try:
            return self.indexing_pipeline.process_documents(
                documents=documents,
                append=append,
            )

        except Exception as exc:
            logger.exception("RAG in-memory document indexing failed.")

            raise RAGPipelineExecutionError(
                "Failed to index the supplied documents."
            ) from exc

    # ======================================================
    # QUERY
    # ======================================================

    def query(
        self,
        question: str,
        top_k: int | None = None,
        include_sources: bool = True,
    ) -> QueryPipelineResult:
        """Retrieve context and generate an answer."""

        if not isinstance(question, str) or not question.strip():
            raise RAGPipelineConfigurationError(
                "Question must be a non-empty string."
            )

        if top_k is not None:
            if (
                isinstance(top_k, bool)
                or not isinstance(top_k, int)
                or top_k <= 0
            ):
                raise RAGPipelineConfigurationError(
                    "top_k must be a positive integer or None."
                )

        if not isinstance(include_sources, bool):
            raise RAGPipelineConfigurationError(
                "include_sources must be a boolean."
            )

        try:
            return self.query_pipeline.execute(
                question=question.strip(),
                top_k=top_k,
                include_sources=include_sources,
            )

        except Exception as exc:
            logger.exception("RAG query execution failed.")

            raise RAGPipelineExecutionError(
                "Failed to execute RAG query."
            ) from exc
