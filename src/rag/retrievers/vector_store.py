
import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS

from src.utils.setting import settings


logger = logging.getLogger(__name__)


# =========================================================
# CUSTOM EXCEPTIONS
# =========================================================

class VectorStoreError(Exception):
    """Base exception for vector store operations."""


class VectorStoreConfigurationError(VectorStoreError):
    """Raised when vector store configuration is invalid."""


class VectorStoreInitializationError(VectorStoreError):
    """Raised when the vector store cannot be initialized."""


class VectorStoreNotInitializedError(VectorStoreError):
    """Raised when an operation requires an initialized vector store."""


class VectorStoreDocumentError(VectorStoreError):
    """Raised when invalid documents are provided."""


class VectorStorePersistenceError(VectorStoreError):
    """Raised when saving or loading a vector store fails."""


class VectorStoreSearchError(VectorStoreError):
    """Raised when vector similarity search fails."""


# =========================================================
# FAISS VECTOR STORE MANAGER
# =========================================================

class VectorStoreManager:
    """
    Manages FAISS vector store operations.

    Responsibilities:
        - Create a FAISS index from documents.
        - Add documents to an existing index.
        - Save an index locally.
        - Load an existing index.
        - Perform similarity searches.
        - Return search results with similarity scores.

    The embedding provider is injected into this class.
    """

    DEFAULT_INDEX_NAME = "index"

    def __init__(
        self,
        embedding_provider: Embeddings,
        index_path: str | Path | None = None,
        index_name: str = DEFAULT_INDEX_NAME,
    ) -> None:
        """
        Initialize the vector store manager.

        If index_path is not explicitly provided, the path is
        read from VECTOR_STORE_PATH in the environment settings.
        """

        if not isinstance(embedding_provider, Embeddings):
            raise VectorStoreConfigurationError(
                "A valid LangChain Embeddings implementation is required."
            )

        if not isinstance(index_name, str) or not index_name.strip():
            raise VectorStoreConfigurationError(
                "FAISS index name cannot be empty."
            )

        selected_path = (
            index_path
            if index_path is not None
            else settings.VECTOR_STORE_PATH
        )

        if not isinstance(selected_path, (str, Path)):
            raise VectorStoreConfigurationError(
                "Vector store path must be a string or Path."
            )

        if not str(selected_path).strip():
            raise VectorStoreConfigurationError(
                "Vector store path cannot be empty."
            )

        try:
            self.embedding_provider = embedding_provider
            self.index_path = Path(selected_path).expanduser()
            self.index_name = index_name.strip()
            self._vector_store: FAISS | None = None

            logger.info(
                "Vector store manager initialized. "
                "Provider: FAISS, path: %s",
                self.index_path,
            )

        except (TypeError, ValueError) as exc:
            raise VectorStoreConfigurationError(
                "Invalid vector store configuration."
            ) from exc

    # =====================================================
    # DOCUMENT VALIDATION
    # =====================================================

    @staticmethod
    def validate_documents(
        documents: list[Document],
    ) -> None:
        """Validate documents before indexing."""

        if not isinstance(documents, list):
            raise VectorStoreDocumentError(
                "Documents must be provided as a list."
            )

        if not documents:
            raise VectorStoreDocumentError(
                "At least one document is required."
            )

        for index, document in enumerate(documents):

            if not isinstance(document, Document):
                raise VectorStoreDocumentError(
                    f"Item at index {index} must be a LangChain Document."
                )

            if not isinstance(document.page_content, str):
                raise VectorStoreDocumentError(
                    f"Document at index {index} must contain string content."
                )

            if not document.page_content.strip():
                raise VectorStoreDocumentError(
                    f"Document at index {index} has empty content."
                )

            if not isinstance(document.metadata, dict):
                raise VectorStoreDocumentError(
                    f"Document metadata at index {index} must be a dictionary."
                )

    # =====================================================
    # CREATE VECTOR STORE
    # =====================================================

    def create_from_documents(
        self,
        documents: list[Document],
    ) -> FAISS:
        """
        Create a new FAISS index from documents.

        This replaces the existing in-memory index.
        """

        self.validate_documents(documents)

        try:
            logger.info(
                "Creating FAISS index from %d documents.",
                len(documents),
            )

            vector_store = FAISS.from_documents(
                documents=documents,
                embedding=self.embedding_provider,
            )

            self._vector_store = vector_store

            logger.info(
                "FAISS index created successfully."
            )

            return self._vector_store

        except Exception as exc:
            self._vector_store = None

            logger.exception(
                "Failed to create FAISS vector store."
            )

            raise VectorStoreInitializationError(
                "Unable to create FAISS index from documents."
            ) from exc

    # =====================================================
    # ADD DOCUMENTS
    # =====================================================

    def add_documents(
        self,
        documents: list[Document],
    ) -> list[str]:
        """
        Add documents to an existing FAISS index.

        The index must already be created or loaded.
        """

        self.validate_documents(documents)
        self._ensure_initialized()

        try:
            document_ids = self._vector_store.add_documents(
                documents=documents
            )

            logger.info(
                "Added %d documents to FAISS index.",
                len(documents),
            )

            return document_ids

        except Exception as exc:
            logger.exception(
                "Failed to add documents to FAISS index."
            )

            raise VectorStoreError(
                "Unable to add documents to FAISS index."
            ) from exc

    # =====================================================
    # SAVE VECTOR STORE
    # =====================================================

    def save(self) -> Path:
        """
        Persist the FAISS index to local storage.

        FAISS creates:
            - index.faiss
            - index.pkl

        The actual filenames use the configured index_name.
        """

        self._ensure_initialized()

        try:
            self.index_path.mkdir(
                parents=True,
                exist_ok=True,
            )

            self._vector_store.save_local(
                folder_path=str(self.index_path),
                index_name=self.index_name,
            )

            logger.info(
                "FAISS index saved successfully at: %s",
                self.index_path,
            )

            return self.index_path

        except Exception as exc:
            logger.exception(
                "Failed to save FAISS index."
            )

            raise VectorStorePersistenceError(
                "Unable to save FAISS index to local storage."
            ) from exc

    # =====================================================
    # LOAD VECTOR STORE
    # =====================================================

    def load(self) -> FAISS:
        """
        Load an existing FAISS index from local storage.

        IMPORTANT:
        LangChain FAISS persistence uses pickle for document
        metadata. Only load indexes from trusted sources.
        """

        if not self.index_path.exists():
            raise VectorStorePersistenceError(
                f"FAISS index directory does not exist: "
                f"{self.index_path}"
            )

        if not self.index_path.is_dir():
            raise VectorStorePersistenceError(
                "FAISS index path must be a directory."
            )

        faiss_file = (
            self.index_path / f"{self.index_name}.faiss"
        )

        pickle_file = (
            self.index_path / f"{self.index_name}.pkl"
        )

        if not faiss_file.is_file() or not pickle_file.is_file():
            raise VectorStorePersistenceError(
                "FAISS index files are missing. Expected files: "
                f"{faiss_file.name} and {pickle_file.name}."
            )

        try:
            logger.info(
                "Loading FAISS index from: %s",
                self.index_path,
            )

            vector_store = FAISS.load_local(
                folder_path=str(self.index_path),
                embeddings=self.embedding_provider,
                index_name=self.index_name,
                allow_dangerous_deserialization=True,
            )

            self._vector_store = vector_store

            logger.info(
                "FAISS index loaded successfully."
            )

            return self._vector_store

        except Exception as exc:
            self._vector_store = None

            logger.exception(
                "Failed to load FAISS index."
            )

            raise VectorStorePersistenceError(
                "Unable to load FAISS index. Verify the index files, "
                "permissions, trusted origin and embedding model compatibility."
            ) from exc

    # =====================================================
    # SIMILARITY SEARCH
    # =====================================================

    def similarity_search(
        self,
        query: str,
        k: int = 5,
    ) -> list[Document]:
        """Retrieve the most relevant documents for a query."""

        self._validate_search_input(query, k)
        self._ensure_initialized()

        try:
            results = self._vector_store.similarity_search(
                query=query.strip(),
                k=k,
            )

            logger.info(
                "Similarity search returned %d documents.",
                len(results),
            )

            return results

        except Exception as exc:
            logger.exception(
                "FAISS similarity search failed."
            )

            raise VectorStoreSearchError(
                "Unable to perform vector similarity search."
            ) from exc

    # =====================================================
    # SIMILARITY SEARCH WITH SCORES
    # =====================================================

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 5,
    ) -> list[tuple[Document, float]]:
        """
        Retrieve documents with FAISS distance scores.

        For the default FAISS L2 distance strategy, lower
        scores indicate closer vectors. Scores are distances,
        not probabilities or confidence percentages.
        """

        self._validate_search_input(query, k)
        self._ensure_initialized()

        try:
            results = self._vector_store.similarity_search_with_score(
                query=query.strip(),
                k=k,
            )

            logger.info(
                "Similarity search with scores returned %d documents.",
                len(results),
            )

            return results

        except Exception as exc:
            logger.exception(
                "FAISS similarity search with scores failed."
            )

            raise VectorStoreSearchError(
                "Unable to perform similarity search with scores."
            ) from exc

    # =====================================================
    # INTERNAL VALIDATION
    # =====================================================

    @staticmethod
    def _validate_search_input(
        query: str,
        k: int,
    ) -> None:
        """Validate similarity search parameters."""

        if not isinstance(query, str) or not query.strip():
            raise VectorStoreSearchError(
                "Search query cannot be empty."
            )

        if (
            isinstance(k, bool)
            or not isinstance(k, int)
            or k <= 0
        ):
            raise VectorStoreSearchError(
                "Search result count k must be a positive integer."
            )

    def _ensure_initialized(self) -> None:
        """Ensure that the FAISS vector store is initialized."""

        if self._vector_store is None:
            raise VectorStoreNotInitializedError(
                "FAISS vector store is not initialized. "
                "Create or load an index before performing this operation."
            )

    # =====================================================
    # GET VECTOR STORE
    # =====================================================

    def get_vector_store(self) -> FAISS:
        """Return the currently initialized FAISS vector store."""

        self._ensure_initialized()

        return self._vector_store
