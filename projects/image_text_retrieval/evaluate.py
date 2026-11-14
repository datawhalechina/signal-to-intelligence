"""Compatibility exports for the shared cross-modal retrieval metrics."""

from projects.retrieval_metrics import (
    RetrievalResult,
    evaluate_bidirectional,
    evaluate_retrieval,
    flatten_metrics,
)

__all__ = (
    "RetrievalResult",
    "evaluate_bidirectional",
    "evaluate_retrieval",
    "flatten_metrics",
)
