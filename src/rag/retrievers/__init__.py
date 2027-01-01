
"""
Retriever package.

Provides FAISS vector store management, document retrieval,
retrieval result models, and retriever factory functionality.
"""

# ==========================================
# VECTOR STORE
# ==========================================

from src.rag.retrievers.vector_store import (
    VectorStoreManager,
    VectorStoreError,
    VectorStoreConfigurationError,
    VectorStoreInitializationError,
    VectorStoreNotInitializedError,
    VectorStoreDocumentError,
    VectorStorePersistenceError,
    VectorStoreSearchError,
)

# ==========================================
# DOCUMENT RETRIEVER
# ==========================================

from src.rag.retrievers.document_retriever import (
    DocumentRetriever,
    RetrievalResult,
    RetrievalResponse,
    DocumentRetrieverError,
    InvalidRetrievalConfigurationError,
    InvalidRetrievalQueryError,
    DocumentRetrievalError,
)

# ==========================================
# RETRIEVER FACTORY
# ==========================================

from src.rag.retrievers.retriever_factory import (
    RetrieverFactory,
    RetrieverFactoryError,
    UnsupportedVectorStoreProviderError,
    RetrieverConfigurationError,
    RetrieverInitializationError,
)


# ==========================================
# PUBLIC PACKAGE API
# ==========================================

__all__ = [
    # Vector store
    "VectorStoreManager",
    "VectorStoreError",
    "VectorStoreConfigurationError",
    "VectorStoreInitializationError",
    "VectorStoreNotInitializedError",
    "VectorStoreDocumentError",
    "VectorStorePersistenceError",
    "VectorStoreSearchError",

    # Document retriever
    "DocumentRetriever",
    "RetrievalResult",
    "RetrievalResponse",
    "DocumentRetrieverError",
    "InvalidRetrievalConfigurationError",
    "InvalidRetrievalQueryError",
    "DocumentRetrievalError",

    # Retriever factory
    "RetrieverFactory",
    "RetrieverFactoryError",
    "UnsupportedVectorStoreProviderError",
    "RetrieverConfigurationError",
    "RetrieverInitializationError",
]
