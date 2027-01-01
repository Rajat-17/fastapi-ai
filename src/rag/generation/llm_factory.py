
"""
LLM Factory Module

Creates and initializes the configured Large Language Model provider.

Supported providers:
- Ollama
- OpenAI
"""

import logging
from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel

from src.utils.setting import settings
from src.rag.generation.llm_provider import (
    LLMProvider,
    LLMProviderError,
    OllamaLLMProvider,
    OpenAILLMProvider,
)


logger = logging.getLogger(__name__)


# ==========================================
# CUSTOM EXCEPTIONS
# ==========================================

class LLMFactoryError(Exception):
    """Base exception for LLM factory errors."""


class UnsupportedLLMProviderError(LLMFactoryError):
    """Raised when the configured LLM provider is unsupported."""


class LLMFactoryInitializationError(LLMFactoryError):
    """Raised when the LLM factory cannot initialize a model."""


# ==========================================
# LLM FACTORY
# ==========================================

class LLMFactory:
    """
    Factory responsible for creating LLM providers and models.

    Provider selection is controlled through LLM_PROVIDER
    in the application environment configuration.
    """

    SUPPORTED_PROVIDERS = {
        "ollama": OllamaLLMProvider,
        "openai": OpenAILLMProvider,
    }

    @classmethod
    def create_provider(
        cls,
        provider: Optional[str] = None,
    ) -> LLMProvider:
        """
        Create an LLM provider instance.

        Args:
            provider: Optional provider name.
                      If not provided, LLM_PROVIDER from settings is used.

        Returns:
            LLMProvider: Configured provider instance.

        Raises:
            UnsupportedLLMProviderError:
                If the provider is not supported.
            LLMFactoryInitializationError:
                If provider creation fails.
        """

        provider_name = (
            provider or settings.LLM_PROVIDER
        ).strip().lower()

        if not provider_name:
            raise UnsupportedLLMProviderError(
                "LLM provider cannot be empty."
            )

        provider_class = cls.SUPPORTED_PROVIDERS.get(provider_name)

        if provider_class is None:
            supported = ", ".join(cls.SUPPORTED_PROVIDERS.keys())

            raise UnsupportedLLMProviderError(
                f"Unsupported LLM provider: '{provider_name}'. "
                f"Supported providers: {supported}."
            )

        try:
            logger.info(
                "Creating LLM provider: %s",
                provider_name,
            )

            provider_instance = provider_class()

            logger.info(
                "LLM provider instance created successfully: %s",
                provider_name,
            )

            return provider_instance

        except Exception as exc:
            logger.exception(
                "Failed to create LLM provider: %s",
                provider_name,
            )

            raise LLMFactoryInitializationError(
                f"Could not create LLM provider '{provider_name}'."
            ) from exc

    @classmethod
    def create_model(
        cls,
        provider: Optional[str] = None,
    ) -> BaseChatModel:
        """
        Create and initialize a chat model.

        Args:
            provider: Optional provider name.
                      If not provided, LLM_PROVIDER from settings is used.

        Returns:
            BaseChatModel: Initialized LangChain chat model.

        Raises:
            LLMFactoryError:
                If the factory cannot create the model.
            LLMProviderError:
                If the selected provider fails during initialization.
        """

        try:
            llm_provider = cls.create_provider(provider)

            logger.info(
                "Initializing chat model using provider: %s",
                llm_provider.get_provider_name(),
            )

            model = llm_provider.get_model()

            logger.info(
                "Chat model initialized successfully."
            )

            return model

        except LLMFactoryError:
            raise

        except LLMProviderError:
            logger.exception(
                "LLM provider failed during model initialization."
            )
            raise

        except Exception as exc:
            logger.exception(
                "Unexpected error while creating the LLM model."
            )

            raise LLMFactoryInitializationError(
                "Failed to create the LLM model."
            ) from exc

    @classmethod
    def get_available_providers(cls) -> list[str]:
        """
        Return the list of supported LLM providers.

        Returns:
            list[str]: Supported provider names.
        """

        return list(cls.SUPPORTED_PROVIDERS.keys())
