
import logging
from abc import ABC
from typing import Final

from langchain_core.embeddings import Embeddings

from src.utils.setting import settings


logger = logging.getLogger(__name__)


# =========================================================
# CUSTOM EXCEPTIONS
# =========================================================

class EmbeddingError(Exception):
    """Base exception for embedding-related errors."""


class EmbeddingProviderError(EmbeddingError):
    """Raised when an embedding provider cannot be initialized."""


class EmbeddingDependencyError(EmbeddingProviderError):
    """Raised when a required provider package is unavailable."""


class InvalidEmbeddingInputError(EmbeddingError):
    """Raised when invalid text is provided for embedding."""


class EmbeddingGenerationError(EmbeddingError):
    """Raised when embedding generation fails."""


# =========================================================
# COMMON EMBEDDING PROVIDER INTERFACE
# =========================================================

class EmbeddingProvider(Embeddings, ABC):
    """
    Common interface for all embedding providers.

    Every provider implements:
    - embed_documents()
    - embed_query()
    """

    PROVIDER_NAME: Final[str] = "base"

    @staticmethod
    def validate_texts(texts: list[str]) -> None:
        """Validate text input before generating embeddings."""

        if not isinstance(texts, list):
            raise InvalidEmbeddingInputError(
                "Embedding input must be a list of strings."
            )

        if not texts:
            raise InvalidEmbeddingInputError(
                "At least one text is required for embedding."
            )

        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise InvalidEmbeddingInputError(
                    f"Text at index {index} must be a string."
                )

            if not text.strip():
                raise InvalidEmbeddingInputError(
                    f"Text at index {index} cannot be empty."
                )

    @staticmethod
    def validate_embedding_result(
        embeddings: list[list[float]],
        expected_count: int,
    ) -> None:
        """Validate generated document embedding vectors."""

        if not isinstance(embeddings, list):
            raise EmbeddingGenerationError(
                "Provider returned an invalid embedding result."
            )

        if len(embeddings) != expected_count:
            raise EmbeddingGenerationError(
                "Embedding count does not match input count. "
                f"Expected {expected_count}, received {len(embeddings)}."
            )

        expected_dimensions = None

        for index, vector in enumerate(embeddings):
            if not isinstance(vector, list) or not vector:
                raise EmbeddingGenerationError(
                    f"Embedding vector at index {index} is invalid."
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                for value in vector
            ):
                raise EmbeddingGenerationError(
                    f"Embedding vector at index {index} "
                    "contains non-numeric values."
                )

            if expected_dimensions is None:
                expected_dimensions = len(vector)
            elif len(vector) != expected_dimensions:
                raise EmbeddingGenerationError(
                    "Embedding vectors have inconsistent dimensions."
                )

    @staticmethod
    def validate_query_embedding(
        embedding: list[float],
        provider_name: str,
    ) -> None:
        """Validate a generated query embedding."""

        if not isinstance(embedding, list) or not embedding:
            raise EmbeddingGenerationError(
                f"{provider_name} returned an invalid query embedding."
            )

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            for value in embedding
        ):
            raise EmbeddingGenerationError(
                f"{provider_name} returned non-numeric "
                "query embedding values."
            )

    def get_provider_name(self) -> str:
        """Return the provider name."""

        return self.PROVIDER_NAME


# =========================================================
# OLLAMA EMBEDDING PROVIDER
# =========================================================

class OllamaEmbeddingProvider(EmbeddingProvider):
    """Embedding provider implementation using Ollama."""

    PROVIDER_NAME: Final[str] = "ollama"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:

        selected_model = (
            model or settings.EMBEDDING_MODEL
        ).strip()

        selected_base_url = (
            base_url or settings.EMBEDDING_BASE_URL
        ).strip()

        if not selected_model:
            raise EmbeddingProviderError(
                "Ollama embedding model cannot be empty."
            )

        if not selected_base_url:
            raise EmbeddingProviderError(
                "Ollama base URL cannot be empty."
            )

        try:
            from langchain_ollama import OllamaEmbeddings

        except ImportError as exc:
            raise EmbeddingDependencyError(
                "Ollama embeddings require langchain-ollama. "
                "Install it using: pip install langchain-ollama"
            ) from exc

        try:
            self.model = selected_model
            self.base_url = selected_base_url

            self._client = OllamaEmbeddings(
                model=self.model,
                base_url=self.base_url,
            )

            logger.info(
                "Ollama embedding provider initialized. Model: %s",
                self.model,
            )

        except Exception as exc:
            logger.exception(
                "Failed to initialize Ollama embedding provider."
            )

            raise EmbeddingProviderError(
                "Unable to initialize the Ollama embedding provider."
            ) from exc

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        self.validate_texts(texts)

        try:
            embeddings = self._client.embed_documents(texts)

            self.validate_embedding_result(
                embeddings=embeddings,
                expected_count=len(texts),
            )

            return embeddings

        except EmbeddingError:
            raise

        except Exception as exc:
            logger.exception(
                "Ollama document embedding generation failed."
            )

            raise EmbeddingGenerationError(
                "Failed to generate document embeddings using Ollama."
            ) from exc

    def embed_query(self, text: str) -> list[float]:

        self.validate_texts([text])

        try:
            embedding = self._client.embed_query(text)

            self.validate_query_embedding(
                embedding=embedding,
                provider_name="Ollama",
            )

            return embedding

        except EmbeddingError:
            raise

        except Exception as exc:
            logger.exception(
                "Ollama query embedding generation failed."
            )

            raise EmbeddingGenerationError(
                "Failed to generate query embedding using Ollama."
            ) from exc


# =========================================================
# OPENAI EMBEDDING PROVIDER
# =========================================================

class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Embedding provider implementation using OpenAI."""

    PROVIDER_NAME: Final[str] = "openai"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        dimensions: int | None = None,
    ) -> None:

        selected_model = (
            model or "text-embedding-3-small"
        ).strip()

        selected_api_key = (
            api_key
            if api_key is not None
            else settings.OPENAI_API_KEY
        )

        if not selected_model:
            raise EmbeddingProviderError(
                "OpenAI embedding model cannot be empty."
            )

        if not selected_api_key or not selected_api_key.strip():
            raise EmbeddingProviderError(
                "OpenAI API key is missing. "
                "Configure OPENAI_API_KEY in your .env file."
            )

        if dimensions is not None:
            if (
                isinstance(dimensions, bool)
                or not isinstance(dimensions, int)
                or dimensions <= 0
            ):
                raise EmbeddingProviderError(
                    "Embedding dimensions must be a positive integer."
                )

        try:
            from langchain_openai import OpenAIEmbeddings

        except ImportError as exc:
            raise EmbeddingDependencyError(
                "OpenAI embeddings require langchain-openai. "
                "Install it using: pip install langchain-openai"
            ) from exc

        try:
            self.model = selected_model
            self.dimensions = dimensions

            client_options = {
                "model": self.model,
                "api_key": selected_api_key,
            }

            if dimensions is not None:
                client_options["dimensions"] = dimensions

            self._client = OpenAIEmbeddings(**client_options)

            logger.info(
                "OpenAI embedding provider initialized. Model: %s",
                self.model,
            )

        except Exception as exc:
            logger.exception(
                "Failed to initialize OpenAI embedding provider."
            )

            raise EmbeddingProviderError(
                "Unable to initialize the OpenAI embedding provider. "
                "Check the API key and model configuration."
            ) from exc

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        self.validate_texts(texts)

        try:
            embeddings = self._client.embed_documents(texts)

            self.validate_embedding_result(
                embeddings=embeddings,
                expected_count=len(texts),
            )

            return embeddings

        except EmbeddingError:
            raise

        except Exception as exc:
            logger.exception(
                "OpenAI document embedding generation failed."
            )

            raise EmbeddingGenerationError(
                "Failed to generate document embeddings using OpenAI."
            ) from exc

    def embed_query(self, text: str) -> list[float]:

        self.validate_texts([text])

        try:
            embedding = self._client.embed_query(text)

            self.validate_query_embedding(
                embedding=embedding,
                provider_name="OpenAI",
            )

            return embedding

        except EmbeddingError:
            raise

        except Exception as exc:
            logger.exception(
                "OpenAI query embedding generation failed."
            )

            raise EmbeddingGenerationError(
                "Failed to generate query embedding using OpenAI."
            ) from exc
