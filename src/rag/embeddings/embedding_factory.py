
import logging

from src.rag.embeddings.embedding_provider import (
    EmbeddingProvider,
    EmbeddingProviderError,
    OllamaEmbeddingProvider,
    OpenAIEmbeddingProvider,
)
from src.utils.setting import settings


logger = logging.getLogger(__name__)


# =========================================================
# CUSTOM EXCEPTIONS
# =========================================================

class EmbeddingFactoryError(Exception):
    """Base exception for embedding factory errors."""


class UnsupportedEmbeddingProviderError(EmbeddingFactoryError):
    """Raised when an unsupported embedding provider is configured."""


class EmbeddingConfigurationError(EmbeddingFactoryError):
    """Raised when embedding configuration is invalid."""


# =========================================================
# EMBEDDING FACTORY
# =========================================================

class EmbeddingFactory:
    """
    Factory responsible for creating embedding provider instances.

    Supported providers:
        - ollama
        - openai

    Configuration is loaded from the central settings singleton.
    Explicit arguments override configured values.
    """

    DEFAULT_PROVIDER = "ollama"
    DEFAULT_OLLAMA_MODEL = "nomic-embed-text"
    DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
    DEFAULT_OPENAI_MODEL = "text-embedding-3-small"

    @classmethod
    def create_provider(
        cls,
        provider: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        dimensions: int | None = None,
    ) -> EmbeddingProvider:
        """
        Create an embedding provider.

        Explicit arguments override .env configuration.
        """

        selected_provider = (
            provider
            if provider is not None
            else settings.EMBEDDING_PROVIDER
        )

        if not isinstance(selected_provider, str):
            raise EmbeddingConfigurationError(
                "Embedding provider must be a string."
            )

        selected_provider = selected_provider.strip().lower()

        if not selected_provider:
            selected_provider = cls.DEFAULT_PROVIDER

        if selected_provider == "ollama":
            return cls._create_ollama_provider(
                model=model,
                base_url=base_url,
            )

        if selected_provider == "openai":
            return cls._create_openai_provider(
                model=model,
                api_key=api_key,
                dimensions=dimensions,
            )

        raise UnsupportedEmbeddingProviderError(
            f"Unsupported embedding provider: {selected_provider}. "
            "Supported providers: ollama, openai."
        )

    @classmethod
    def _create_ollama_provider(
        cls,
        model: str | None = None,
        base_url: str | None = None,
    ) -> OllamaEmbeddingProvider:
        """Create an Ollama embedding provider."""

        selected_model = (
            model
            if model is not None
            else settings.EMBEDDING_MODEL
        )

        selected_base_url = (
            base_url
            if base_url is not None
            else settings.EMBEDDING_BASE_URL
        )

        if not isinstance(selected_model, str) or not selected_model.strip():
            raise EmbeddingConfigurationError(
                "Ollama embedding model cannot be empty."
            )

        if (
            not isinstance(selected_base_url, str)
            or not selected_base_url.strip()
        ):
            raise EmbeddingConfigurationError(
                "Ollama embedding base URL cannot be empty."
            )

        try:
            logger.info(
                "Initializing Ollama embedding provider. Model: %s",
                selected_model.strip(),
            )

            return OllamaEmbeddingProvider(
                model=selected_model.strip(),
                base_url=selected_base_url.strip(),
            )

        except EmbeddingProviderError:
            logger.exception(
                "Failed to initialize Ollama embedding provider."
            )
            raise

    @classmethod
    def _create_openai_provider(
        cls,
        model: str | None = None,
        api_key: str | None = None,
        dimensions: int | None = None,
    ) -> OpenAIEmbeddingProvider:
        """Create an OpenAI embedding provider."""

        selected_model = (
            model
            if model is not None
            else settings.EMBEDDING_MODEL
        )

        selected_api_key = (
            api_key
            if api_key is not None
            else settings.OPENAI_API_KEY
        )

        if not isinstance(selected_model, str) or not selected_model.strip():
            raise EmbeddingConfigurationError(
                "OpenAI embedding model cannot be empty."
            )

        if dimensions is not None:
            if (
                isinstance(dimensions, bool)
                or not isinstance(dimensions, int)
                or dimensions <= 0
            ):
                raise EmbeddingConfigurationError(
                    "Embedding dimensions must be a positive integer."
                )

        if (
            not isinstance(selected_api_key, str)
            or not selected_api_key.strip()
        ):
            raise EmbeddingConfigurationError(
                "OpenAI API key is missing. "
                "Configure OPENAI_API_KEY in your .env file."
            )

        try:
            logger.info(
                "Initializing OpenAI embedding provider. Model: %s",
                selected_model.strip(),
            )

            return OpenAIEmbeddingProvider(
                model=selected_model.strip(),
                api_key=selected_api_key.strip(),
                dimensions=dimensions,
            )

        except EmbeddingProviderError:
            logger.exception(
                "Failed to initialize OpenAI embedding provider."
            )
            raise

    @classmethod
    def get_available_providers(cls) -> list[str]:
        """Return the supported embedding provider names."""

        return ["ollama", "openai"]
