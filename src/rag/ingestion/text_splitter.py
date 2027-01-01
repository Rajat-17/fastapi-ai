
import logging
from typing import Final

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.utils.setting import settings


logger = logging.getLogger(__name__)


# ==========================================
# CUSTOM EXCEPTIONS
# ==========================================

class TextSplitterError(Exception):
    """Base exception for text splitting errors."""


class InvalidChunkConfigurationError(TextSplitterError):
    """Raised when chunk size or overlap configuration is invalid."""


class InvalidDocumentError(TextSplitterError):
    """Raised when an input document is invalid."""


class EmptyChunkError(TextSplitterError):
    """Raised when text splitting produces empty chunks."""


# ==========================================
# TEXT SPLITTER
# ==========================================

class TextSplitter:

    DEFAULT_CHUNK_SIZE: Final[int] = settings.RAG_CHUNK_SIZE
    DEFAULT_CHUNK_OVERLAP: Final[int] = settings.RAG_CHUNK_OVERLAP

    DEFAULT_SEPARATORS: Final[list[str]] = [
        "\n\n",
        "\n",
        " ",
        "",
    ]

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        separators: list[str] | None = None,
    ) -> None:
        """
        Initialize the text splitter.

        Args:
            chunk_size: Maximum number of characters per chunk.
            chunk_overlap: Number of overlapping characters between chunks.
            separators: Preferred text splitting boundaries.
        """

        self.validate_configuration(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS.copy()

        self.splitter = self.create_splitter()

        logger.info(
            "TextSplitter initialized: chunk_size=%s, overlap=%s",
            self.chunk_size,
            self.chunk_overlap,
        )

    # ==========================================
    # CONFIGURATION VALIDATION
    # ==========================================

    def validate_configuration(
        self,
        chunk_size: int,
        chunk_overlap: int,
    ) -> None:
        """
        Validate chunk size and overlap configuration.

        Args:
            chunk_size: Maximum characters per chunk.
            chunk_overlap: Number of shared characters between chunks.

        Raises:
            InvalidChunkConfigurationError:
                If the configuration is invalid.
        """

        if (
            not isinstance(chunk_size, int)
            or isinstance(chunk_size, bool)
            or chunk_size <= 0
        ):
            raise InvalidChunkConfigurationError(
                "chunk_size must be a positive integer."
            )

        if (
            not isinstance(chunk_overlap, int)
            or isinstance(chunk_overlap, bool)
            or chunk_overlap < 0
        ):
            raise InvalidChunkConfigurationError(
                "chunk_overlap must be a non-negative integer."
            )

        if chunk_overlap >= chunk_size:
            raise InvalidChunkConfigurationError(
                "chunk_overlap must be smaller than chunk_size."
            )

    # ==========================================
    # CREATE LANGCHAIN SPLITTER
    # ==========================================

    def create_splitter(self) -> RecursiveCharacterTextSplitter:
        """
        Create and configure the LangChain recursive text splitter.

        Returns:
            RecursiveCharacterTextSplitter instance.
        """

        return RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=self.separators,
            keep_separator=True,
            add_start_index=True,
        )

    # ==========================================
    # SPLIT DOCUMENTS
    # ==========================================

    def split_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:
        """
        Split input documents into smaller chunks.

        Each original document is split independently so its metadata
        can be preserved and its local chunk indexes can be tracked.

        Args:
            documents: List of cleaned LangChain Document objects.

        Returns:
            List of chunked LangChain Document objects.

        Raises:
            InvalidDocumentError: If input documents are invalid.
            EmptyChunkError: If no valid chunks are generated.
        """

        if not isinstance(documents, list):
            raise InvalidDocumentError(
                "documents must be a list of LangChain Document objects."
            )

        if not documents:
            raise InvalidDocumentError(
                "No documents provided for text splitting."
            )

        all_chunks: list[Document] = []

        for document_index, document in enumerate(documents):

            if not isinstance(document, Document):
                raise InvalidDocumentError(
                    f"Invalid document at index {document_index}."
                )

            if not isinstance(document.page_content, str):
                raise InvalidDocumentError(
                    f"Document content at index {document_index} must be a string."
                )

            if not document.page_content.strip():
                logger.warning(
                    "Skipping empty document at index %s",
                    document_index,
                )
                continue

            # Split one document at a time to preserve its metadata.
            document_chunks = self.splitter.split_documents([document])

            # Add chunk-specific metadata.
            document_chunks = self.add_chunk_metadata(
                chunks=document_chunks,
                document_index=document_index,
            )

            all_chunks.extend(document_chunks)

        self.validate_chunks(all_chunks)

        logger.info(
            "Text splitting completed: input_documents=%s, output_chunks=%s",
            len(documents),
            len(all_chunks),
        )

        return all_chunks

    # ==========================================
    # ADD CHUNK METADATA
    # ==========================================

    def add_chunk_metadata(
        self,
        chunks: list[Document],
        document_index: int,
    ) -> list[Document]:
        """
        Add chunk-specific metadata to generated chunks.

        Existing source metadata is preserved.

        Args:
            chunks: Chunks generated from one original document.
            document_index: Index of the original document in the input list.

        Returns:
            Chunks containing additional metadata.
        """

        total_chunks = len(chunks)
        updated_chunks: list[Document] = []

        for chunk_index, chunk in enumerate(chunks):

            # Copy metadata to avoid modifying the original document.
            metadata = dict(chunk.metadata)

            metadata.update({
                "document_index": document_index,
                "chunk_index": chunk_index,
                "chunk_index_in_document": chunk_index,
                "chunk_size": len(chunk.page_content),
                "total_chunks_in_document": total_chunks,
            })

            updated_chunks.append(
                Document(
                    page_content=chunk.page_content,
                    metadata=metadata,
                )
            )

        return updated_chunks

    # ==========================================
    # VALIDATE GENERATED CHUNKS
    # ==========================================

    def validate_chunks(
        self,
        chunks: list[Document],
    ) -> None:
        """
        Validate generated chunks before returning them.

        Args:
            chunks: Generated LangChain Document chunks.

        Raises:
            EmptyChunkError: If no valid chunks are available.
        """

        if not chunks:
            raise EmptyChunkError(
                "Text splitting did not generate any valid chunks."
            )

        for index, chunk in enumerate(chunks):

            if not isinstance(chunk, Document):
                raise EmptyChunkError(
                    f"Invalid chunk object at index {index}."
                )

            if not chunk.page_content or not chunk.page_content.strip():
                raise EmptyChunkError(
                    f"Empty chunk detected at index {index}."
                )

            if len(chunk.page_content) > self.chunk_size:
                raise EmptyChunkError(
                    f"Chunk at index {index} exceeds the configured chunk size."
                )
