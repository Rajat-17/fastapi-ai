
"""
Embedding package.

Provides embedding provider implementations and factory utilities.
"""

from src.rag.embeddings.embedding_provider import (
    EmbeddingProvider,
    OllamaEmbeddingProvider,
    OpenAIEmbeddingProvider,
    EmbeddingError,
    EmbeddingProviderError,
    EmbeddingDependencyError,
    InvalidEmbeddingInputError,
    EmbeddingGenerationError,
)

from src.rag.embeddings.embedding_factory import (
    EmbeddingFactory,
    EmbeddingFactoryError,
    UnsupportedEmbeddingProviderError,
    EmbeddingConfigurationError,
)


__all__ = [
    # Provider interface and implementations
    "EmbeddingProvider",
    "OllamaEmbeddingProvider",
    "OpenAIEmbeddingProvider",

    # Provider exceptions
    "EmbeddingError",
    "EmbeddingProviderError",
    "EmbeddingDependencyError",
    "InvalidEmbeddingInputError",
    "EmbeddingGenerationError",

    # Factory
    "EmbeddingFactory",

    # Factory exceptions
    "EmbeddingFactoryError",
    "UnsupportedEmbeddingProviderError",
    "EmbeddingConfigurationError",
]
