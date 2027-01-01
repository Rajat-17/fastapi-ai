
# ==========================================
# DOCUMENT SCHEMAS
# ==========================================

from src.rag.schemas.document import (
    DocumentCollection,
    DocumentMetadata,
    DocumentSchema,
)


# ==========================================
# RAG SCHEMAS
# ==========================================

from src.rag.schemas.rag import (
    GenerationRequest,
    GenerationResponseSchema,
    RAGBaseSchema,
    RAGRequest,
    RAGResponse,
    RetrievalRequest,
    RetrievedDocumentSchema,
    RetrievalResponseSchema,
)


# ==========================================
# PUBLIC EXPORTS
# ==========================================

__all__ = [
    # Document schemas
    "DocumentMetadata",
    "DocumentSchema",
    "DocumentCollection",

    # Base schema
    "RAGBaseSchema",

    # Retrieval schemas
    "RetrievalRequest",
    "RetrievedDocumentSchema",
    "RetrievalResponseSchema",

    # Generation schemas
    "GenerationRequest",
    "GenerationResponseSchema",

    # Complete RAG schemas
    "RAGRequest",
    "RAGResponse",
]
