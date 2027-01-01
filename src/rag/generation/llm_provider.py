
"""
LLM Provider Module

Provides a common interface for configuring and initializing
different Large Language Model providers such as Ollama and OpenAI.
"""

import logging
from abc import ABC, abstractmethod
from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from src.utils.setting import settings


logger = logging.getLogger(__name__)


# ==========================================
# CUSTOM EXCEPTIONS
# ==========================================

class LLMProviderError(Exception):
    """Base exception for LLM provider errors."""


class LLMProviderConfigurationError(LLMProviderError):
    """Raised when LLM provider configuration is invalid."""


class LLMProviderInitializationError(LLMProviderError):
    """Raised when an LLM provider cannot be initialized."""


class LLMDependencyError(LLMProviderError):
    """Raised when a required LLM dependency is unavailable."""


# ==========================================
# BASE LLM PROVIDER
# ==========================================

class LLMProvider(ABC):
    """
    Abstract base class for LLM providers.
    """

    def __init__(self):
        self._model: Optional[BaseChatModel] = None

    @abstractmethod
    def initialize(self) -> BaseChatModel:
        """Initialize and return the chat model."""
        raise NotImplementedError

    def get_model(self) -> BaseChatModel:
        """
        Return the initialized chat model.

        Initializes the model only once.
        """

        if self._model is None:
            self._model = self.initialize()

        return self._model

    def get_provider_name(self) -> str:
        """Return the provider name."""
        return self.__class__.__name__


# ==========================================
# OLLAMA LLM PROVIDER
# ==========================================

class OllamaLLMProvider(LLMProvider):
    """Ollama chat model provider."""

    def initialize(self) -> BaseChatModel:
        """Initialize the Ollama chat model."""

        try:
            model_name = settings.LLM_MODEL
            base_url = settings.LLM_BASE_URL
            temperature = settings.LLM_TEMPERATURE
            max_tokens = settings.LLM_MAX_TOKENS
            timeout = settings.LLM_TIMEOUT

            if not model_name or not model_name.strip():
                raise LLMProviderConfigurationError(
                    "LLM_MODEL cannot be empty."
                )

            if not base_url or not base_url.strip():
                raise LLMProviderConfigurationError(
                    "LLM_BASE_URL cannot be empty for Ollama."
                )

            if not 0 <= temperature <= 2:
                raise LLMProviderConfigurationError(
                    "LLM_TEMPERATURE must be between 0 and 2."
                )

            if max_tokens <= 0:
                raise LLMProviderConfigurationError(
                    "LLM_MAX_TOKENS must be greater than zero."
                )

            if timeout <= 0:
                raise LLMProviderConfigurationError(
                    "LLM_TIMEOUT must be greater than zero."
                )

            logger.info(
                "Initializing Ollama LLM provider with model: %s",
                model_name,
            )

            self._model = ChatOllama(
                model=model_name,
                base_url=base_url,
                temperature=temperature,
                num_predict=max_tokens,
                client_kwargs={"timeout": timeout},
            )

            logger.info("Ollama LLM provider initialized successfully.")

            return self._model

        except LLMProviderError:
            raise

        except ImportError as exc:
            logger.exception("Ollama dependency is unavailable.")

            raise LLMDependencyError(
                "Ollama dependency is missing. "
                "Install it using: pip install langchain-ollama"
            ) from exc

        except Exception as exc:
            logger.exception("Failed to initialize Ollama LLM provider.")

            raise LLMProviderInitializationError(
                f"Failed to initialize Ollama provider: {exc}"
            ) from exc


# ==========================================
# OPENAI LLM PROVIDER
# ==========================================

class OpenAILLMProvider(LLMProvider):
    """OpenAI chat model provider."""

    def initialize(self) -> BaseChatModel:
        """Initialize the OpenAI chat model."""

        try:
            from langchain_openai import ChatOpenAI

            model_name = settings.LLM_MODEL
            temperature = settings.LLM_TEMPERATURE
            max_tokens = settings.LLM_MAX_TOKENS
            timeout = settings.LLM_TIMEOUT
            max_retries = settings.LLM_MAX_RETRIES
            api_key = settings.OPENAI_API_KEY

            if not model_name or not model_name.strip():
                raise LLMProviderConfigurationError(
                    "LLM_MODEL cannot be empty."
                )

            if not 0 <= temperature <= 2:
                raise LLMProviderConfigurationError(
                    "LLM_TEMPERATURE must be between 0 and 2."
                )

            if max_tokens <= 0:
                raise LLMProviderConfigurationError(
                    "LLM_MAX_TOKENS must be greater than zero."
                )

            if timeout <= 0:
                raise LLMProviderConfigurationError(
                    "LLM_TIMEOUT must be greater than zero."
                )

            if max_retries < 0:
                raise LLMProviderConfigurationError(
                    "LLM_MAX_RETRIES cannot be negative."
                )

            if not api_key:
                raise LLMProviderConfigurationError(
                    "OPENAI_API_KEY is required when using OpenAI."
                )

            logger.info(
                "Initializing OpenAI LLM provider with model: %s",
                model_name,
            )

            self._model = ChatOpenAI(
                model=model_name,
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                max_retries=max_retries,
            )

            logger.info("OpenAI LLM provider initialized successfully.")

            return self._model

        except LLMProviderError:
            raise

        except ImportError as exc:
            logger.exception("OpenAI dependency is unavailable.")

            raise LLMDependencyError(
                "OpenAI dependency is missing. "
                "Install it using: pip install langchain-openai"
            ) from exc

        except Exception as exc:
            logger.exception("Failed to initialize OpenAI LLM provider.")

            raise LLMProviderInitializationError(
                f"Failed to initialize OpenAI provider: {exc}"
            ) from exc
