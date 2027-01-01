
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from langchain_core.documents import Document


logger = logging.getLogger(__name__)


# ==========================================
# CUSTOM EXCEPTIONS
# ==========================================

class RetrievalEvaluationError(Exception):
    """Base exception for retrieval evaluation errors."""


class InvalidEvaluationInputError(RetrievalEvaluationError):
    """Raised when evaluation input is invalid."""


class RetrievalMetricCalculationError(RetrievalEvaluationError):
    """Raised when a retrieval metric cannot be calculated."""


# ==========================================
# EVALUATION RESULT
# ==========================================

@dataclass
class RetrievalEvaluationResult:
    """
    Stores retrieval evaluation metrics.

    Attributes:
        precision_at_k: Proportion of retrieved documents that are relevant.
        recall_at_k: Proportion of relevant documents successfully retrieved.
        f1_at_k: Harmonic mean of precision and recall.
        reciprocal_rank: Reciprocal rank of the first relevant result.
        hit_rate_at_k: Whether at least one relevant result was retrieved.
        ndcg_at_k: Normalized discounted cumulative gain.
        k: Number of results considered.
        retrieved_count: Number of retrieved documents.
        relevant_count: Number of known relevant documents.
        relevant_retrieved_count: Number of relevant retrieved documents.
        metadata: Additional evaluation information.
    """

    precision_at_k: float
    recall_at_k: float
    f1_at_k: float
    reciprocal_rank: float
    hit_rate_at_k: float
    ndcg_at_k: float

    k: int
    retrieved_count: int
    relevant_count: int
    relevant_retrieved_count: int

    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert evaluation results into a dictionary."""

        return {
            "precision_at_k": self.precision_at_k,
            "recall_at_k": self.recall_at_k,
            "f1_at_k": self.f1_at_k,
            "reciprocal_rank": self.reciprocal_rank,
            "hit_rate_at_k": self.hit_rate_at_k,
            "ndcg_at_k": self.ndcg_at_k,
            "k": self.k,
            "retrieved_count": self.retrieved_count,
            "relevant_count": self.relevant_count,
            "relevant_retrieved_count": self.relevant_retrieved_count,
            "metadata": self.metadata,
        }


# ==========================================
# RETRIEVAL EVALUATOR
# ==========================================

class RetrievalEvaluator:
    """
    Evaluates the quality of document retrieval.

    Supports:
        - Precision@K
        - Recall@K
        - F1@K
        - Mean Reciprocal Rank (MRR)
        - Hit Rate@K
        - Normalized Discounted Cumulative Gain (NDCG@K)

    The evaluator is independent of the vector database and retrieval
    implementation. It can evaluate standard, hybrid, and graph retrieval
    results as long as document identifiers can be extracted.
    """

    def __init__(self, default_k: int = 5) -> None:
        """
        Initialize the retrieval evaluator.

        Args:
            default_k: Default number of retrieved results to evaluate.
        """

        self._validate_k(default_k)
        self.default_k = default_k

        logger.info(
            "RetrievalEvaluator initialized with default_k=%s",
            default_k,
        )

    # ==========================================
    # MAIN EVALUATION METHOD
    # ==========================================

    def evaluate(
        self,
        retrieved_documents: Sequence[Any],
        relevant_document_ids: set[str] | list[str],
        k: int | None = None,
        relevance_scores: dict[str, float] | None = None,
    ) -> RetrievalEvaluationResult:
        """
        Evaluate retrieval results against known relevant documents.

        Args:
            retrieved_documents:
                Ordered retrieval results. Supports LangChain Documents,
                RetrievalResult objects, and dictionaries.

            relevant_document_ids:
                IDs of documents known to be relevant to the query.

            k:
                Number of top-ranked documents to evaluate.
                Uses default_k when omitted.

            relevance_scores:
                Optional graded relevance mapping.
                Example: {"doc-001": 3, "doc-002": 2, "doc-003": 1}

                Higher values indicate greater relevance.

        Returns:
            RetrievalEvaluationResult containing all evaluation metrics.

        Raises:
            InvalidEvaluationInputError:
                If input data is invalid.
        """

        effective_k = self.default_k if k is None else k

        self._validate_k(effective_k)

        relevant_ids = self._validate_relevant_ids(
            relevant_document_ids
        )

        retrieved_ids = self._extract_document_ids(
            retrieved_documents
        )

        top_k_ids = retrieved_ids[:effective_k]

        relevant_retrieved = [
            document_id
            for document_id in top_k_ids
            if document_id in relevant_ids
        ]

        precision = self.precision_at_k(
            retrieved_ids,
            relevant_ids,
            effective_k,
        )

        recall = self.recall_at_k(
            retrieved_ids,
            relevant_ids,
            effective_k,
        )

        f1 = self.f1_score(precision, recall)

        reciprocal_rank = self.reciprocal_rank(
            retrieved_ids,
            relevant_ids,
            effective_k,
        )

        hit_rate = self.hit_rate_at_k(
            retrieved_ids,
            relevant_ids,
            effective_k,
        )

        ndcg = self.ndcg_at_k(
            retrieved_ids,
            relevant_ids,
            effective_k,
            relevance_scores,
        )

        result = RetrievalEvaluationResult(
            precision_at_k=precision,
            recall_at_k=recall,
            f1_at_k=f1,
            reciprocal_rank=reciprocal_rank,
            hit_rate_at_k=hit_rate,
            ndcg_at_k=ndcg,
            k=effective_k,
            retrieved_count=len(top_k_ids),
            relevant_count=len(relevant_ids),
            relevant_retrieved_count=len(relevant_retrieved),
            metadata={
                "retrieved_document_ids": top_k_ids,
                "relevant_document_ids": sorted(relevant_ids),
            },
        )

        logger.info(
            "Retrieval evaluation completed: precision=%.4f recall=%.4f "
            "f1=%.4f mrr=%.4f ndcg=%.4f",
            precision,
            recall,
            f1,
            reciprocal_rank,
            ndcg,
        )

        return result

    # ==========================================
    # PRECISION@K
    # ==========================================

    @staticmethod
    def precision_at_k(
        retrieved_ids: Sequence[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """
        Calculate Precision@K.

        Precision@K = Relevant retrieved documents / K

        Uses K as the denominator, even when fewer than K documents
        were retrieved.
        """

        top_k = retrieved_ids[:k]

        if not top_k:
            return 0.0

        relevant_count = sum(
            document_id in relevant_ids
            for document_id in top_k
        )

        return relevant_count / k

    # ==========================================
    # RECALL@K
    # ==========================================

    @staticmethod
    def recall_at_k(
        retrieved_ids: Sequence[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """
        Calculate Recall@K.

        Recall@K = Relevant retrieved documents / Total relevant documents
        """

        if not relevant_ids:
            return 0.0

        top_k = retrieved_ids[:k]

        relevant_count = sum(
            document_id in relevant_ids
            for document_id in top_k
        )

        return relevant_count / len(relevant_ids)

    # ==========================================
    # F1 SCORE
    # ==========================================

    @staticmethod
    def f1_score(
        precision: float,
        recall: float,
    ) -> float:
        """Calculate the harmonic mean of precision and recall."""

        if precision + recall == 0:
            return 0.0

        return (
            2 * precision * recall
        ) / (precision + recall)

    # ==========================================
    # RECIPROCAL RANK
    # ==========================================

    @staticmethod
    def reciprocal_rank(
        retrieved_ids: Sequence[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """
        Calculate Reciprocal Rank for one query.

        Reciprocal Rank = 1 / Rank of first relevant document.
        """

        for rank, document_id in enumerate(
            retrieved_ids[:k],
            start=1,
        ):
            if document_id in relevant_ids:
                return 1.0 / rank

        return 0.0

    # ==========================================
    # HIT RATE@K
    # ==========================================

    @staticmethod
    def hit_rate_at_k(
        retrieved_ids: Sequence[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """
        Calculate Hit Rate@K for one query.

        Returns 1.0 if at least one relevant document is retrieved,
        otherwise returns 0.0.
        """

        return float(
            any(
                document_id in relevant_ids
                for document_id in retrieved_ids[:k]
            )
        )

    # ==========================================
    # NDCG@K
    # ==========================================

    @staticmethod
    def ndcg_at_k(
        retrieved_ids: Sequence[str],
        relevant_ids: set[str],
        k: int,
        relevance_scores: dict[str, float] | None = None,
    ) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain.

        When relevance_scores is provided, graded relevance is used.

        Otherwise, binary relevance is used:
            Relevant document = 1
            Irrelevant document = 0
        """

        if k < 1:
            raise InvalidEvaluationInputError(
                "k must be greater than zero."
            )

        if not relevant_ids:
            return 0.0

        scores = relevance_scores or {}

        def get_gain(document_id: str) -> float:
            if document_id not in relevant_ids:
                return 0.0

            score = scores.get(document_id, 1.0)

            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or score < 0
            ):
                raise InvalidEvaluationInputError(
                    f"Invalid relevance score for {document_id}."
                )

            return float(score)

        retrieved_gains = [
            get_gain(document_id)
            for document_id in retrieved_ids[:k]
        ]

        dcg = sum(
            gain / math.log2(rank + 1)
            for rank, gain in enumerate(
                retrieved_gains,
                start=1,
            )
        )

        ideal_gains = sorted(
            [
                get_gain(document_id)
                for document_id in relevant_ids
            ],
            reverse=True,
        )[:k]

        idcg = sum(
            gain / math.log2(rank + 1)
            for rank, gain in enumerate(
                ideal_gains,
                start=1,
            )
        )

        if idcg == 0:
            return 0.0

        return dcg / idcg

    # ==========================================
    # DOCUMENT ID EXTRACTION
    # ==========================================

    @classmethod
    def _extract_document_ids(
        cls,
        retrieved_documents: Sequence[Any],
    ) -> list[str]:
        """
        Extract document IDs from supported retrieval result types.

        Supported formats:
            1. LangChain Document
            2. RetrievalResult with a .document attribute
            3. Dictionary containing document_id or metadata
        """

        if isinstance(retrieved_documents, (str, bytes)):
            raise InvalidEvaluationInputError(
                "retrieved_documents must be a sequence of documents."
            )

        if not isinstance(retrieved_documents, Sequence):
            raise InvalidEvaluationInputError(
                "retrieved_documents must be a sequence."
            )

        document_ids = []

        for index, item in enumerate(retrieved_documents):

            if isinstance(item, Document):
                document_id = item.metadata.get("document_id")

            elif hasattr(item, "document"):
                document = item.document

                if not isinstance(document, Document):
                    raise InvalidEvaluationInputError(
                        f"Invalid document object at index {index}."
                    )

                document_id = document.metadata.get("document_id")

            elif isinstance(item, dict):
                metadata = item.get("metadata", {})

                if not isinstance(metadata, dict):
                    metadata = {}

                document_id = (
                    item.get("document_id")
                    or metadata.get("document_id")
                )

            else:
                raise InvalidEvaluationInputError(
                    f"Unsupported retrieval result at index {index}."
                )

            if not isinstance(document_id, str) or not document_id.strip():
                raise InvalidEvaluationInputError(
                    f"Missing document_id at index {index}. "
                    "Assign stable document IDs before evaluation."
                )

            document_ids.append(document_id.strip())

        return document_ids

    # ==========================================
    # INPUT VALIDATION
    # ==========================================

    @staticmethod
    def _validate_k(k: int) -> None:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise InvalidEvaluationInputError(
                "k must be a positive integer."
            )

    @staticmethod
    def _validate_relevant_ids(
        relevant_document_ids: set[str] | list[str],
    ) -> set[str]:

        if not isinstance(relevant_document_ids, (set, list)):
            raise InvalidEvaluationInputError(
                "relevant_document_ids must be a set or list of strings."
            )

        if not all(
            isinstance(document_id, str)
            and document_id.strip()
            for document_id in relevant_document_ids
        ):
            raise InvalidEvaluationInputError(
                "All relevant document IDs must be non-empty strings."
            )

        return {
            document_id.strip()
            for document_id in relevant_document_ids
        }
