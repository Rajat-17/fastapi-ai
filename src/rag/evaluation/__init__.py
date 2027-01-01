
"""
RAG evaluation package.

Provides retrieval, response, and combined RAG evaluation
capabilities.
"""

from src.rag.evaluation.retrieval_evaluator import (
    RetrievalEvaluator,
    RetrievalEvaluationResult,
    RetrievalEvaluationError,
    InvalidEvaluationInputError,
    RetrievalMetricCalculationError,
)

from src.rag.evaluation.response_evaluator import (
    ResponseEvaluator,
    ResponseEvaluationResult,
    ResponseEvaluationError,
    InvalidResponseEvaluationInputError,
    ResponseEvaluationGenerationError,
    ResponseEvaluationParsingError,
)

from src.rag.evaluation.rag_evaluator import (
    RAGEvaluator,
    RAGEvaluationResult,
    RAGEvaluationError,
    InvalidRAGEvaluationInputError,
    RAGEvaluationExecutionError,
)


__all__ = [
    # Retrieval evaluation
    "RetrievalEvaluator",
    "RetrievalEvaluationResult",
    "RetrievalEvaluationError",
    "InvalidEvaluationInputError",
    "RetrievalMetricCalculationError",

    # Response evaluation
    "ResponseEvaluator",
    "ResponseEvaluationResult",
    "ResponseEvaluationError",
    "InvalidResponseEvaluationInputError",
    "ResponseEvaluationGenerationError",
    "ResponseEvaluationParsingError",

    # Combined RAG evaluation
    "RAGEvaluator",
    "RAGEvaluationResult",
    "RAGEvaluationError",
    "InvalidRAGEvaluationInputError",
    "RAGEvaluationExecutionError",
]
