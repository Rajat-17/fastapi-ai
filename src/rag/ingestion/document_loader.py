
"""
Document Loader
===============

Loads supported local document formats and converts their contents
into standardized LangChain Document objects.

Supported formats:
    - PDF
    - TXT
    - Markdown
    - DOCX
"""

import logging
from pathlib import Path
from typing import Final

from docx import Document as WordDocument
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


# ==========================================================
# LOGGER CONFIGURATION
# ==========================================================

logger = logging.getLogger(__name__)


# ==========================================================
# CUSTOM EXCEPTIONS
# ==========================================================

class DocumentLoaderError(Exception):
    """Base exception for document loading failures."""


class UnsupportedFileTypeError(DocumentLoaderError):
    """Raised when the file format is not supported."""


class DocumentNotFoundError(DocumentLoaderError):
    """Raised when the requested document does not exist."""


class DocumentLoadError(DocumentLoaderError):
    """Raised when document content cannot be extracted."""


class EmptyDocumentError(DocumentLoaderError):
    """Raised when a document contains no usable text."""


# ==========================================================
# DOCUMENT LOADER
# ==========================================================

class DocumentLoader:
    """
    Loads local documents and converts them into LangChain
    Document objects with standardized metadata.
    """

    SUPPORTED_EXTENSIONS: Final[set[str]] = {
        ".pdf",
        ".txt",
        ".md",
        ".docx",
    }

    def load_document(self, file_path: str | Path) -> list[Document]:
        """
        Identify the document format and load the document.

        Args:
            file_path: Local path of the document.

        Returns:
            A list of LangChain Document objects.

        Raises:
            DocumentNotFoundError: If the file does not exist.
            UnsupportedFileTypeError: If the extension is unsupported.
            DocumentLoadError: If extraction fails.
            EmptyDocumentError: If no usable text is found.
        """

        path = self.validate_file(file_path)

        logger.info(
            "Starting document loading",
            extra={
                "file_name": path.name,
                "file_type": path.suffix.lower(),
            },
        )

        loaders = {
            ".pdf": self.load_pdf,
            ".txt": self.load_text,
            ".md": self.load_markdown,
            ".docx": self.load_docx,
        }

        loader = loaders[path.suffix.lower()]

        try:
            documents = loader(path)

            if not documents:
                raise EmptyDocumentError(
                    f"No content extracted from: {path.name}"
                )

            logger.info(
                "Document loaded successfully",
                extra={
                    "file_name": path.name,
                    "document_count": len(documents),
                },
            )

            return documents

        except DocumentLoaderError:
            raise

        except Exception as exc:
            logger.exception(
                "Unexpected error while loading document: %s",
                path.name,
            )
            raise DocumentLoadError(
                f"Failed to load document: {path.name}"
            ) from exc

    def validate_file(self, file_path: str | Path) -> Path:
        """
        Validate the document path and its extension.

        Args:
            file_path: Local document path.

        Returns:
            Resolved and validated pathlib Path.

        Raises:
            DocumentNotFoundError: If the file is missing.
            UnsupportedFileTypeError: If the format is unsupported.
        """

        if not file_path:
            raise DocumentNotFoundError(
                "Document path cannot be empty."
            )

        path = Path(file_path).expanduser()

        if not path.exists():
            raise DocumentNotFoundError(
                f"Document does not exist: {path}"
            )

        if not path.is_file():
            raise DocumentLoadError(
                f"Provided path is not a file: {path}"
            )

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(
                f"Unsupported file format: {extension}. "
                f"Supported formats: "
                f"{', '.join(sorted(self.SUPPORTED_EXTENSIONS))}"
            )

        return path.resolve()

    def load_pdf(self, file_path: str | Path) -> list[Document]:
        """
        Extract text from a PDF document.

        PyPDFLoader extracts PDF content page by page.

        Args:
            file_path: PDF document path.

        Returns:
            List of LangChain Documents, normally one per PDF page.
            Page metadata includes both zero-based and one-based
            page numbering.
        """

        path = Path(file_path)

        try:
            loader = PyPDFLoader(str(path))
            documents = loader.load()

            valid_documents: list[Document] = []

            for index, document in enumerate(documents):
                document.page_content = document.page_content.strip()

                document.metadata.update({
                    "source": path.name,
                    "file_name": path.name,
                    "file_type": "pdf",
                    "file_path": str(path.resolve()),
                    "page": index,
                    "page_number": index + 1,
                })

                if document.page_content:
                    valid_documents.append(document)

            if not valid_documents:
                raise EmptyDocumentError(
                    f"No readable text found in PDF: {path.name}"
                )

            return valid_documents

        except DocumentLoaderError:
            raise

        except Exception as exc:
            logger.exception("PDF extraction failed: %s", path.name)
            raise DocumentLoadError(
                f"Unable to extract PDF content: {path.name}"
            ) from exc

    def load_text(self, file_path: str | Path) -> list[Document]:
        """
        Extract text from a TXT file.

        Args:
            file_path: TXT document path.

        Returns:
            A list containing one LangChain Document.
        """

        return self._load_plain_text(file_path, "txt")

    def load_markdown(
        self,
        file_path: str | Path,
    ) -> list[Document]:
        """
        Extract text from a Markdown file.

        Markdown content is preserved, including headings,
        lists, links and other Markdown syntax.

        Args:
            file_path: Markdown document path.

        Returns:
            A list containing one LangChain Document.
        """

        return self._load_plain_text(file_path, "markdown")

    def _load_plain_text(
        self,
        file_path: str | Path,
        file_type: str,
    ) -> list[Document]:
        """
        Internal helper to read UTF-8 or Windows-1252 text files.

        Args:
            file_path: Text document path.
            file_type: Document format identifier.

        Returns:
            A list containing one LangChain Document.

        Raises:
            DocumentLoadError: If text cannot be decoded or read.
            EmptyDocumentError: If the file contains no text.
        """

        path = Path(file_path)

        try:
            content = None

            for encoding in ("utf-8-sig", "cp1252"):
                try:
                    content = path.read_text(encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue

            if content is None:
                raise DocumentLoadError(
                    f"Unable to decode text file: {path.name}"
                )

            content = content.strip()

            if not content:
                raise EmptyDocumentError(
                    f"Document contains no text: {path.name}"
                )

            return [
                Document(
                    page_content=content,
                    metadata={
                        "source": path.name,
                        "file_name": path.name,
                        "file_type": file_type,
                        "file_path": str(path.resolve()),
                    },
                )
            ]

        except DocumentLoaderError:
            raise

        except Exception as exc:
            logger.exception(
                "Text extraction failed: %s",
                path.name,
            )
            raise DocumentLoadError(
                f"Unable to read text file: {path.name}"
            ) from exc

    def load_docx(self, file_path: str | Path) -> list[Document]:
        """
        Extract paragraphs and tables from a Word document.

        Args:
            file_path: DOCX document path.

        Returns:
            A list containing one LangChain Document.
        """

        path = Path(file_path)

        try:
            word_document = WordDocument(str(path))

            content_parts: list[str] = []

            # Extract paragraphs.
            for paragraph in word_document.paragraphs:
                text = paragraph.text.strip()

                if text:
                    content_parts.append(text)

            # Extract table content.
            for table in word_document.tables:
                for row in table.rows:
                    cells = [
                        cell.text.strip()
                        for cell in row.cells
                    ]

                    if any(cells):
                        content_parts.append(" | ".join(cells))

            content = "\n\n".join(content_parts).strip()

            if not content:
                raise EmptyDocumentError(
                    f"No readable text found in DOCX: {path.name}"
                )

            return [
                Document(
                    page_content=content,
                    metadata={
                        "source": path.name,
                        "file_name": path.name,
                        "file_type": "docx",
                        "file_path": str(path.resolve()),
                    },
                )
            ]

        except DocumentLoaderError:
            raise

        except Exception as exc:
            logger.exception(
                "DOCX extraction failed: %s",
                path.name,
            )
            raise DocumentLoadError(
                f"Unable to extract DOCX content: {path.name}"
            ) from exc
