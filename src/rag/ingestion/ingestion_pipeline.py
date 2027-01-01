
import logging

from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from src.rag.ingestion.document_loader import DocumentLoader
from src.rag.ingestion.text_cleaner import TextCleaner
from src.rag.ingestion.text_splitter import TextSplitter


logger = logging.getLogger(__name__)


# ==========================================
# CUSTOM EXCEPTIONS
# ==========================================

class IngestionPipelineError(Exception):
    """Base exception for ingestion pipeline errors."""


class InvalidSourcePathError(IngestionPipelineError):
    """Raised when the source file or directory is invalid."""


class EmptyIngestionResultError(IngestionPipelineError):
    """Raised when ingestion produces no usable chunks."""


# ==========================================
# INGESTION RESULT MODELS
# ==========================================

@dataclass
class IngestionSummary:
    """
    Statistics collected during document ingestion.
    """

    files_discovered: int = 0
    files_processed: int = 0
    failed_files: int = 0
    documents_loaded: int = 0
    chunks_created: int = 0

    errors: list[str] = field(default_factory=list)


@dataclass
class IngestionResult:
    """
    Complete result returned by the ingestion pipeline.

    documents:
        Generated LangChain Document chunks.

    summary:
        Statistics and errors collected during ingestion.
    """

    documents: list[Document]
    summary: IngestionSummary


# ==========================================
# INGESTION PIPELINE
# ==========================================

class IngestionPipeline:

    def __init__(
        self,
        document_loader: DocumentLoader | None = None,
        text_cleaner: TextCleaner | None = None,
        text_splitter: TextSplitter | None = None,
    ) -> None:
        """
        Initialize the ingestion pipeline.

        Dependencies can be injected or created automatically.

        Args:
            document_loader: Document loading component.
            text_cleaner: Text cleaning component.
            text_splitter: Text splitting component.
        """

        self.document_loader = document_loader or DocumentLoader()
        self.text_cleaner = text_cleaner or TextCleaner()
        self.text_splitter = text_splitter or TextSplitter()

        logger.info("IngestionPipeline initialized.")

    # ==========================================
    # INGEST SINGLE FILE
    # ==========================================

    def ingest_file(
        self,
        file_path: str | Path,
    ) -> IngestionResult:
        """
        Load, clean and split one source file.

        Args:
            file_path: Path to the source document.

        Returns:
            IngestionResult containing chunks and statistics.

        Raises:
            InvalidSourcePathError: If the source path is invalid.
            IngestionPipelineError: If ingestion fails.
        """

        path = Path(file_path)

        if not path.exists() or not path.is_file():
            raise InvalidSourcePathError(
                f"Source file does not exist: {path}"
            )

        logger.info("Starting ingestion for file: %s", path)

        try:
            # Step 1: Load source document.
            loaded_documents = self.document_loader.load_document(path)

            if not loaded_documents:
                raise EmptyIngestionResultError(
                    f"No content extracted from file: {path}"
                )

            # Step 2: Clean extracted text.
            chunks = self.process_documents(loaded_documents)

            if not chunks:
                raise EmptyIngestionResultError(
                    f"No chunks generated from file: {path}"
                )

            summary = IngestionSummary(
                files_discovered=1,
                files_processed=1,
                documents_loaded=len(loaded_documents),
                chunks_created=len(chunks),
            )

            logger.info(
                "File ingestion completed: file=%s, documents=%s, chunks=%s",
                path.name,
                len(loaded_documents),
                len(chunks),
            )

            return IngestionResult(
                documents=chunks,
                summary=summary,
            )

        except IngestionPipelineError:
            raise

        except Exception as exc:
            logger.exception(
                "File ingestion failed: %s",
                path,
            )

            raise IngestionPipelineError(
                f"Failed to ingest file '{path}': {exc}"
            ) from exc

    # ==========================================
    # INGEST DIRECTORY
    # ==========================================

    def ingest_directory(
        self,
        directory_path: str | Path,
        recursive: bool = True,
    ) -> IngestionResult:
        """
        Ingest supported documents from a local directory.

        Files that fail ingestion are recorded in the summary.
        Other files continue processing.

        Args:
            directory_path: Directory containing source documents.
            recursive: Whether to include files in subdirectories.

        Returns:
            IngestionResult containing all generated chunks
            and directory-level statistics.

        Raises:
            InvalidSourcePathError: If the directory is invalid.
        """

        directory = Path(directory_path)

        if not directory.exists() or not directory.is_dir():
            raise InvalidSourcePathError(
                f"Source directory does not exist: {directory}"
            )

        logger.info(
            "Starting directory ingestion: %s",
            directory,
        )

        # Discover supported files.
        if recursive:
            discovered_files = [
                path
                for path in directory.rglob("*")
                if path.is_file()
                and path.suffix.lower()
                in self.document_loader.SUPPORTED_EXTENSIONS
            ]
        else:
            discovered_files = [
                path
                for path in directory.iterdir()
                if path.is_file()
                and path.suffix.lower()
                in self.document_loader.SUPPORTED_EXTENSIONS
            ]

        # Sort to keep processing order predictable.
        discovered_files.sort()

        summary = IngestionSummary(
            files_discovered=len(discovered_files),
        )

        all_chunks: list[Document] = []

        logger.info(
            "Discovered %s supported files.",
            len(discovered_files),
        )

        # Process each file independently.
        for file_path in discovered_files:

            try:
                result = self.ingest_file(file_path)

                all_chunks.extend(result.documents)

                summary.files_processed += 1
                summary.documents_loaded += (
                    result.summary.documents_loaded
                )
                summary.chunks_created += (
                    result.summary.chunks_created
                )

            except Exception as exc:

                summary.failed_files += 1

                error_message = (
                    f"{file_path}: {str(exc)}"
                )

                summary.errors.append(error_message)

                logger.exception(
                    "Skipping file because ingestion failed: %s",
                    file_path,
                )

        logger.info(
            "Directory ingestion completed: discovered=%s, "
            "processed=%s, failed=%s, chunks=%s",
            summary.files_discovered,
            summary.files_processed,
            summary.failed_files,
            summary.chunks_created,
        )

        return IngestionResult(
            documents=all_chunks,
            summary=summary,
        )

    # ==========================================
    # CLEAN AND SPLIT DOCUMENTS
    # ==========================================

    def process_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:
        """
        Clean loaded documents and split them into chunks.

        Args:
            documents: List of loaded LangChain Document objects.

        Returns:
            List of cleaned and chunked Document objects.
        """

        if not documents:
            raise EmptyIngestionResultError(
                "No documents available for processing."
            )

        cleaned_documents: list[Document] = []

        # Clean each document without modifying the original.
        for document in documents:

            cleaned_content = self.text_cleaner.clean_text(
                document.page_content
            )

            cleaned_documents.append(
                Document(
                    page_content=cleaned_content,
                    metadata=dict(document.metadata),
                )
            )

        # Split cleaned documents into chunks.
        chunks = self.text_splitter.split_documents(
            cleaned_documents
        )

        logger.info(
            "Document processing completed: input=%s, chunks=%s",
            len(documents),
            len(chunks),
        )

        return chunks
