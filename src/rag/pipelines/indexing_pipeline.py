
"""
RAG document indexing pipeline.

Loads documents, cleans their text, creates chunks,
generates embeddings, and persists them in FAISS.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from langchain_core.documents import Document

from src.utils.setting import settings
from src.rag.ingestion.document_loader import (
    DocumentLoader,
    DocumentLoaderError,
)
from src.rag.ingestion.text_cleaner import (
    TextCleaner,
    TextCleaningError,
)
from src.rag.ingestion.text_splitter import (
    TextSplitter,
    TextSplitterError,
)
from src.rag.embeddings.embedding_factory import EmbeddingFactory
from src.rag.retrievers.vector_store import (
    VectorStoreManager,
    VectorStoreError,
)


logger = logging.getLogger(__name__)


# ==========================================================
# EXCEPTIONS
# ==========================================================

class IndexingPipelineError(Exception):
    """Base exception for indexing pipeline errors."""


class InvalidIndexingInputError(IndexingPipelineError):
    """Raised when indexing input is invalid."""


class DocumentProcessingError(IndexingPipelineError):
    """Raised when document processing fails."""


class IndexingExecutionError(IndexingPipelineError):
    """Raised when indexing or persistence fails."""


# ==========================================================
# RESULT MODEL
# ==========================================================

@dataclass
class IndexingResult:
    """Represents the outcome of a document indexing operation."""

    source_documents: int
    total_chunks: int
    index_path: str
    document_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert the result into a dictionary."""

        return {
            "source_documents": self.source_documents,
            "total_chunks": self.total_chunks,
            "index_path": self.index_path,
            "document_ids": self.document_ids,
            "metadata": self.metadata,
        }


# ==========================================================
# INDEXING PIPELINE
# ==========================================================

class IndexingPipeline:
    """
    Coordinates document loading, processing and FAISS indexing.

    Workflow:
        Load -> Clean -> Split -> Embed -> Index -> Persist
    """

    def __init__(
        self,
        document_loader: DocumentLoader | None = None,
        text_cleaner: TextCleaner | None = None,
        text_splitter: TextSplitter | None = None,
        vector_store_manager: VectorStoreManager | None = None,
    ) -> None:

        self.document_loader = (
            document_loader
            if document_loader is not None
            else DocumentLoader()
        )

        self.text_cleaner = (
            text_cleaner
            if text_cleaner is not None
            else TextCleaner()
        )

        self.text_splitter = (
            text_splitter
            if text_splitter is not None
            else TextSplitter(
                chunk_size=settings.RAG_CHUNK_SIZE,
                chunk_overlap=settings.RAG_CHUNK_OVERLAP,
            )
        )

        self.vector_store_manager = vector_store_manager

        logger.info("IndexingPipeline initialized.")

    # ======================================================
    # SINGLE FILE
    # ======================================================

    def ingest_file(
        self,
        file_path: str | Path,
        append: bool = False,
    ) -> IndexingResult:
        """Load, process and index one document."""

        path = self._validate_file_path(file_path)

        try:
            documents = self.document_loader.load_document(path)

            if not documents:
                raise DocumentProcessingError(
                    f"No content was extracted from: {path}"
                )

            result = self.process_documents(
                documents=documents,
                append=append,
            )

            result.metadata.update({
                "files_discovered": 1,
                "files_loaded": 1,
                "failed_files": 0,
                "failed_file_errors": [],
            })

            return result

        except IndexingPipelineError:
            raise

        except DocumentLoaderError as exc:
            logger.exception("Document loading failed: %s", path)

            raise DocumentProcessingError(
                f"Failed to load document: {path}"
            ) from exc

        except Exception as exc:
            logger.exception("File indexing failed: %s", path)

            raise IndexingExecutionError(
                f"Failed to index document: {path}"
            ) from exc

    # ======================================================
    # DIRECTORY
    # ======================================================

    def ingest_directory(
        self,
        directory_path: str | Path,
        recursive: bool = True,
        append: bool = False,
    ) -> IndexingResult:
        """
        Load and index supported files in a directory.

        Individual file failures are recorded. Successfully loaded
        files continue through the indexing process.
        """

        directory = self._validate_directory_path(directory_path)

        if not isinstance(recursive, bool):
            raise InvalidIndexingInputError(
                "recursive must be a boolean."
            )

        files = self._discover_documents(
            directory=directory,
            recursive=recursive,
        )

        if not files:
            raise InvalidIndexingInputError(
                f"No supported documents found in: {directory}"
            )

        documents: list[Document] = []
        failed_file_errors: list[str] = []
        files_loaded = 0

        for file_path in files:
            try:
                loaded_documents = self.document_loader.load_document(
                    file_path
                )

                if not loaded_documents:
                    raise DocumentProcessingError(
                        "No content was extracted."
                    )

                documents.extend(loaded_documents)
                files_loaded += 1

            except Exception as exc:
                message = f"{file_path}: {exc}"
                failed_file_errors.append(message)

                logger.exception(
                    "Skipping file because loading failed: %s",
                    file_path,
                )

        if not documents:
            raise DocumentProcessingError(
                "No documents could be loaded from the directory. "
                f"Failed files: {len(failed_file_errors)}."
            )

        result = self.process_documents(
            documents=documents,
            append=append,
        )

        result.metadata.update({
            "files_discovered": len(files),
            "files_loaded": files_loaded,
            "failed_files": len(failed_file_errors),
            "failed_file_errors": failed_file_errors,
        })

        logger.info(
            "Directory indexing completed. Discovered: %d, loaded: %d, "
            "failed: %d, chunks: %d",
            len(files),
            files_loaded,
            len(failed_file_errors),
            result.total_chunks,
        )

        return result

    # ======================================================
    # PROCESS DOCUMENTS
    # ======================================================

    def process_documents(
        self,
        documents: Sequence[Document],
        append: bool = False,
    ) -> IndexingResult:
        """Clean, split, embed and index existing LangChain documents."""

        self._validate_documents(documents)

        if not isinstance(append, bool):
            raise InvalidIndexingInputError(
                "append must be a boolean."
            )

        try:
            cleaned_documents = self._clean_documents(documents)

            chunks = self.text_splitter.split_documents(
                cleaned_documents
            )

            if not chunks:
                raise DocumentProcessingError(
                    "Text splitting produced no document chunks."
                )

            self._initialize_vector_store()

            document_ids = self._index_chunks(
                chunks=chunks,
                append=append,
            )

            index_path = self.vector_store_manager.save()

            return IndexingResult(
                source_documents=len(cleaned_documents),
                total_chunks=len(chunks),
                index_path=str(index_path),
                document_ids=document_ids,
                metadata={
                    "vector_store": settings.VECTOR_STORE_PROVIDER,
                    "embedding_provider": settings.EMBEDDING_PROVIDER,
                    "embedding_model": settings.EMBEDDING_MODEL,
                    "chunk_size": settings.RAG_CHUNK_SIZE,
                    "chunk_overlap": settings.RAG_CHUNK_OVERLAP,
                    "append_mode": append,
                },
            )

        except IndexingPipelineError:
            raise

        except (TextCleaningError, TextSplitterError) as exc:
            logger.exception("Document processing failed.")

            raise DocumentProcessingError(
                "Unable to clean or split the documents."
            ) from exc

        except VectorStoreError as exc:
            logger.exception("Vector store operation failed.")

            raise IndexingExecutionError(
                "Vector indexing or persistence failed."
            ) from exc

        except Exception as exc:
            logger.exception("Indexing pipeline failed.")

            raise IndexingExecutionError(
                "Unexpected indexing pipeline failure."
            ) from exc

    # ======================================================
    # CLEAN DOCUMENTS
    # ======================================================

    def _clean_documents(
        self,
        documents: Sequence[Document],
    ) -> list[Document]:
        """Clean document content while preserving metadata."""

        cleaned_documents: list[Document] = []

        for index, document in enumerate(documents):
            try:
                cleaned_content = self.text_cleaner.clean_text(
                    document.page_content
                )

                if not cleaned_content.strip():
                    logger.warning(
                        "Skipping empty document at position %d.",
                        index,
                    )
                    continue

                cleaned_documents.append(
                    Document(
                        page_content=cleaned_content,
                        metadata=dict(document.metadata),
                    )
                )

            except TextCleaningError:
                logger.exception(
                    "Skipping document at position %d because cleaning failed.",
                    index,
                )

        if not cleaned_documents:
            raise DocumentProcessingError(
                "No valid documents remained after text cleaning."
            )

        return cleaned_documents

    # ======================================================
    # VECTOR STORE INITIALIZATION
    # ======================================================

    def _initialize_vector_store(self) -> None:
        """Create the embedding provider and vector store manager."""

        if self.vector_store_manager is not None:
            return

        try:
            embedding_provider = EmbeddingFactory.create_provider()

            self.vector_store_manager = VectorStoreManager(
                embedding_provider=embedding_provider,
                index_path=settings.VECTOR_STORE_PATH,
            )

        except Exception as exc:
            logger.exception("Vector store initialization failed.")

            raise IndexingExecutionError(
                "Unable to initialize the vector store."
            ) from exc

    # ======================================================
    # INDEX CHUNKS
    # ======================================================

    def _index_chunks(
        self,
        chunks: list[Document],
        append: bool,
    ) -> list[str]:
        """Create a new index or append chunks to an existing index."""

        if self.vector_store_manager is None:
            raise IndexingExecutionError(
                "Vector store manager is not initialized."
            )

        if append:
            self.vector_store_manager.load()

            document_ids = self.vector_store_manager.add_documents(
                chunks
            )

            return document_ids or []

        self.vector_store_manager.create_from_documents(chunks)

        # FAISS.from_documents does not return generated document IDs
        # through this manager's current public interface.
        return []

    # ======================================================
    # VALIDATION
    # ======================================================

    @staticmethod
    def _validate_file_path(file_path: str | Path) -> Path:
        """Validate a source file path."""

        if not isinstance(file_path, (str, Path)):
            raise InvalidIndexingInputError(
                "File path must be a string or Path object."
            )

        if not str(file_path).strip():
            raise InvalidIndexingInputError(
                "File path cannot be empty."
            )

        path = Path(file_path).expanduser()

        if not path.exists() or not path.is_file():
            raise InvalidIndexingInputError(
                f"Valid source file not found: {path}"
            )

        return path.resolve()

    @staticmethod
    def _validate_directory_path(
        directory_path: str | Path,
    ) -> Path:
        """Validate a source directory path."""

        if not isinstance(directory_path, (str, Path)):
            raise InvalidIndexingInputError(
                "Directory path must be a string or Path object."
            )

        if not str(directory_path).strip():
            raise InvalidIndexingInputError(
                "Directory path cannot be empty."
            )

        path = Path(directory_path).expanduser()

        if not path.exists() or not path.is_dir():
            raise InvalidIndexingInputError(
                f"Valid source directory not found: {path}"
            )

        return path.resolve()

    @staticmethod
    def _validate_documents(
        documents: Sequence[Document],
    ) -> None:
        """Validate LangChain documents before processing."""

        if not isinstance(documents, Sequence):
            raise InvalidIndexingInputError(
                "Documents must be provided as a sequence."
            )

        if isinstance(documents, (str, bytes)) or not documents:
            raise InvalidIndexingInputError(
                "At least one LangChain Document is required."
            )

        for index, document in enumerate(documents):
            if not isinstance(document, Document):
                raise InvalidIndexingInputError(
                    f"Item at position {index} is not a Document."
                )

            if not isinstance(document.page_content, str):
                raise InvalidIndexingInputError(
                    f"Document content at position {index} must be a string."
                )

            if not isinstance(document.metadata, dict):
                raise InvalidIndexingInputError(
                    f"Document metadata at position {index} must be a dictionary."
                )

    # ======================================================
    # FILE DISCOVERY
    # ======================================================

    @staticmethod
    def _discover_documents(
        directory: Path,
        recursive: bool = True,
    ) -> list[Path]:
        """Discover supported PDF, TXT, Markdown and DOCX files."""

        supported_extensions = {
            ".pdf",
            ".txt",
            ".md",
            ".docx",
        }

        iterator = (
            directory.rglob("*")
            if recursive
            else directory.iterdir()
        )

        return sorted(
            path
            for path in iterator
            if path.is_file()
            and path.suffix.lower() in supported_extensions
        )
