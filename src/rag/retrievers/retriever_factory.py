
import logging
from pathlib import Path
from typing import Any

from src.rag.embeddings.embedding_factory import (
    EmbeddingFactory,
    EmbeddingFactoryError,
)
from src.rag.retrievers.document_retriever import (
    DocumentRetriever,
    DocumentRetrieverError,
)
from src.rag.retrievers.vector_store import (
    VectorStoreManager,
    VectorStoreError,
)
from src.utils.setting import settings


logger = logging.getLogger(__name__)


# ==========================================
# CUSTOM EXCEPTIONS
# ==========================================

class RetrieverFactoryError(Exception):
    """Base exception for retriever factory errors."""


class UnsupportedVectorStoreProviderError(RetrieverFactoryError):
    """Raised when an unsupported vector store provider is configured."""


class RetrieverConfigurationError(RetrieverFactoryError):
    """Raised when retriever configuration is invalid."""


class RetrieverInitializationError(RetrieverFactoryError):
    """Raised when retriever initialization fails."""


# ==========================================
# RETRIEVER FACTORY
# ==========================================

class RetrieverFactory:
    """
    Factory responsible for creating document retrievers
    and their underlying vector store managers.

    Currently supported vector store:
        - FAISS

    This factory creates objects. It does not automatically
    create or load a FAISS index.
    """

    DEFAULT_VECTOR_STORE_PROVIDER = "faiss"

    # ==========================================
    # CREATE VECTOR STORE MANAGER
    # ==========================================

    @classmethod
    def create_vector_store_manager(
        cls,
        embedding_provider: Any | None = None,
        index_path: str | Path | None = None,
    ) -> VectorStoreManager:
        """
        Create a VectorStoreManager using application settings.

        If embedding_provider is not supplied, EmbeddingFactory
        creates the configured embedding provider.

        Note:
            The returned manager is not initialized with an index.
            Call create_from_documents() or load() before searching.
        """

        provider_name = settings.VECTOR_STORE_PROVIDER

        if not isinstance(provider_name, str) or not provider_name.strip():
            provider_name = cls.DEFAULT_VECTOR_STORE_PROVIDER

        provider_name = provider_name.strip().lower()

        if provider_name != "faiss":
            raise UnsupportedVectorStoreProviderError(
                f"Unsupported vector store provider: {provider_name}. "
                "Currently supported provider: faiss."
            )

        selected_index_path = (
            index_path
            if index_path is not None
            else settings.VECTOR_STORE_PATH
        )

        if (
            not isinstance(selected_index_path, (str, Path))
            or not str(selected_index_path).strip()
        ):
            raise RetrieverConfigurationError(
                "Vector store index path must be a non-empty string or Path."
            )

        try:
            if embedding_provider is None:
                embedding_provider = EmbeddingFactory.create_provider()

            logger.info(
                "Creating FAISS vector store manager. Index path: %s",
                selected_index_path,
            )

            manager = VectorStoreManager(
                embedding_provider=embedding_provider,
                index_path=selected_index_path,
            )

            return manager

        except (
            EmbeddingFactoryError,
            VectorStoreError,
            ValueError,
            TypeError,
        ) as exc:
            logger.exception(
                "Failed to create vector store manager."
            )

            raise RetrieverInitializationError(
                "Unable to create the vector store manager."
            ) from exc

    # ==========================================
    # CREATE DOCUMENT RETRIEVER
    # ==========================================

    @classmethod
    def create_retriever(
        cls,
        vector_store_manager: VectorStoreManager | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
        embedding_provider: Any | None = None,
        index_path: str | Path | None = None,
    ) -> DocumentRetriever:
        """
        Create a DocumentRetriever.

        Args:
            vector_store_manager:
                Existing VectorStoreManager. If omitted, a new
                manager is created.

            top_k:
                Number of document chunks to retrieve.
                Defaults to settings.RAG_TOP_K.

            score_threshold:
                Maximum FAISS distance accepted.
                If omitted, settings.RAG_SCORE_THRESHOLD is used.
                Pass 0.0 to disable score filtering.

            embedding_provider:
                Optional embedding provider used only when a
                new VectorStoreManager must be created.

            index_path:
                Optional FAISS persistence directory used only
                when a new manager must be created.

        Returns:
            Configured DocumentRetriever.

        Important:
            The manager must have a loaded or created vector index
            before the retriever can successfully perform searches.
        """

        try:
            if vector_store_manager is None:
                vector_store_manager = cls.create_vector_store_manager(
                    embedding_provider=embedding_provider,
                    index_path=index_path,
                )

            selected_top_k = (
                top_k
                if top_k is not None
                else settings.RAG_TOP_K
            )

            selected_threshold = (
                score_threshold
                if score_threshold is not None
                else settings.RAG_SCORE_THRESHOLD
            )

            logger.info(
                "Creating DocumentRetriever. Top-K: %s, "
                "score threshold: %s",
                selected_top_k,
                selected_threshold,
            )

            retriever = DocumentRetriever(
                vector_store_manager=vector_store_manager,
                top_k=selected_top_k,
                score_threshold=selected_threshold,
            )

            return retriever

        except (
            DocumentRetrieverError,
            RetrieverFactoryError,
            ValueError,
            TypeError,
        ) as exc:
            logger.exception(
                "Failed to create document retriever."
            )

            raise RetrieverInitializationError(
                "Unable to create the document retriever."
            ) from exc

    # ==========================================
    # CONVENIENCE METHOD
    # ==========================================

    @classmethod
    def create(cls) -> DocumentRetriever:
        """
        Create a document retriever using default settings.

        The returned retriever still requires its vector store
        manager to have an index loaded or created before searching.
        """

        return cls.create_retriever()
