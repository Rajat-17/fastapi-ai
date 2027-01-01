"""
RAG generation module.

Provides LLM providers, model factories, prompt management,
and response generation functionality.
"""

from src.rag.generation.llm_factory import (
    LLMFactory,
    LLMFactoryConfigurationError,
    LLMFactoryInitializationError,
    UnsupportedLLMProviderError,
)
from src.rag.generation.llm_provider import (
    LLMProvider,
    OllamaLLMProvider,
    OpenAILLMProvider,
)
from src.rag.generation.prompt_manager import (
    PromptManager,
    PromptManagerError,
)
from src.rag.generation.response_generator import (
    ResponseGenerator,
    ResponseGenerationError,
)

__all__ = [
    "LLMFactory",
    "LLMFactoryConfigurationError",
    "LLMFactoryInitializationError",
    "UnsupportedLLMProviderError",
    "LLMProvider",
    "OllamaLLMProvider",
    "OpenAILLMProvider",
    "PromptManager",
    "PromptManagerError",
    "ResponseGenerator",
    "ResponseGenerationError",
]