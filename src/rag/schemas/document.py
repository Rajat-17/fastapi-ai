
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ==========================================
# DOCUMENT METADATA
# ==========================================

class DocumentMetadata(BaseModel):
    """
    Represents metadata associated with an ingested document.

    Metadata helps identify the document's origin, type,
    location, and other useful information during retrieval.
    """

    model_config = ConfigDict(
        extra="allow",
        validate_assignment=True,
    )

    source: str = Field(
        ...,
        min_length=1,
        description="Origin of the document, such as local or upload.",
    )

    file_name: str = Field(
        ...,
        min_length=1,
        description="Original document file name.",
    )

    file_type: str = Field(
        ...,
        min_length=1,
        description="Document format, such as pdf, txt, md, or docx.",
    )

    file_path: str | None = Field(
        default=None,
        description="Original document path, when available.",
    )

    page_number: int | None = Field(
        default=None,
        ge=1,
        description="Page number for paginated documents.",
    )

    document_id: str | None = Field(
        default=None,
        description="Unique identifier assigned to the document.",
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when this metadata instance was created.",
    )

    @field_validator("source", "file_name", "file_type")
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Value cannot be empty or whitespace.")

        return value

    @field_validator("file_type")
    @classmethod
    def normalize_file_type(cls, value: str) -> str:
        return value.lower().lstrip(".")


# ==========================================
# DOCUMENT MODEL
# ==========================================

class DocumentSchema(BaseModel):
    """
    Represents a document or document chunk in the RAG system.

    This model provides a framework-independent data contract
    for passing document content and metadata between modules.
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    document_id: str | None = Field(
        default=None,
        description="Unique document or chunk identifier.",
    )

    content: str = Field(
        ...,
        min_length=1,
        description="Text content of the document or chunk.",
    )

    metadata: DocumentMetadata = Field(
        ...,
        description="Metadata associated with the document.",
    )

    chunk_index: int | None = Field(
        default=None,
        ge=0,
        description="Zero-based index of the chunk within its source document.",
    )

    total_chunks: int | None = Field(
        default=None,
        ge=1,
        description="Total number of chunks generated from the source document.",
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when this document schema was created.",
    )

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Document content cannot be empty.")

        return value

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()

            if not value:
                raise ValueError("Document ID cannot be empty.")

        return value


# ==========================================
# DOCUMENT COLLECTION
# ==========================================

class DocumentCollection(BaseModel):
    """
    Represents a collection of documents or chunks.

    Useful for passing grouped documents between
    ingestion, indexing, and retrieval operations.
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    documents: list[DocumentSchema] = Field(
        default_factory=list,
        description="Collection of document objects.",
    )

    total_documents: int = Field(
        default=0,
        ge=0,
        description="Number of documents in the collection.",
    )

    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional collection-level metadata.",
    )

    @field_validator("total_documents")
    @classmethod
    def validate_total_documents(
        cls,
        value: int,
        info,
    ) -> int:
        documents = info.data.get("documents", [])

        if value != len(documents):
            raise ValueError(
                "total_documents must match the number of documents."
            )

        return value

    @classmethod
    def from_documents(
        cls,
        documents: list[DocumentSchema],
        metadata: dict[str, Any] | None = None,
    ) -> "DocumentCollection":
        """
        Create a collection and calculate its document count.

        Args:
            documents: List of document schema instances.
            metadata: Optional collection-level metadata.

        Returns:
            DocumentCollection: Validated document collection.
        """

        return cls(
            documents=documents,
            total_documents=len(documents),
            metadata=metadata or {},
        )
