"""Model-independent metrics for bidirectional cross-modal retrieval."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RetrievalResult:
    """Aggregate metrics and one-indexed first-relevant ranks."""

    metrics: dict[str, float]
    first_relevant_ranks: np.ndarray
    ranked_candidate_indices: np.ndarray


def evaluate_retrieval(
    scores: np.ndarray,
    relevance: np.ndarray,
    recall_ks: tuple[int, ...] = (1, 5, 10),
) -> RetrievalResult:
    """Evaluate ranked candidates for every query, including multiple positives."""
    scores = np.asarray(scores, dtype=float)
    relevance = np.asarray(relevance, dtype=bool)
    if scores.ndim != 2 or scores.shape != relevance.shape:
        raise ValueError("scores and relevance must share a two-dimensional shape")
    if not np.isfinite(scores).all():
        raise ValueError("retrieval scores must be finite")
    if scores.shape[0] == 0 or scores.shape[1] == 0:
        raise ValueError("retrieval matrices must not be empty")
    if np.any(np.count_nonzero(relevance, axis=1) == 0):
        raise ValueError("every query must have at least one relevant candidate")
    if not recall_ks or any(k <= 0 for k in recall_ks):
        raise ValueError("recall cutoffs must be positive")

    ranked = np.argsort(-scores, axis=1, kind="stable")
    ranked_relevance = np.take_along_axis(relevance, ranked, axis=1)
    first_ranks = np.argmax(ranked_relevance, axis=1) + 1
    cumulative_positives = np.cumsum(ranked_relevance, axis=1)
    precision_at_rank = cumulative_positives / np.arange(1, scores.shape[1] + 1)
    average_precision = np.sum(precision_at_rank * ranked_relevance, axis=1) / np.sum(
        relevance, axis=1
    )
    metrics = {
        f"recall_at_{k}": float(np.mean(first_ranks <= min(k, scores.shape[1])))
        for k in sorted(set(recall_ks))
    }
    metrics.update(
        {
            "mrr": float(np.mean(1.0 / first_ranks)),
            "map": float(np.mean(average_precision)),
            "median_rank": float(np.median(first_ranks)),
            "mean_rank": float(np.mean(first_ranks)),
            "query_count": float(scores.shape[0]),
            "candidate_count": float(scores.shape[1]),
        }
    )
    return RetrievalResult(metrics, first_ranks, ranked)


def evaluate_bidirectional(
    similarity: np.ndarray,
    source_to_text_relevance: np.ndarray,
    recall_ks: tuple[int, ...] = (1, 5, 10),
    direction_names: tuple[str, str] = ("image_to_text", "text_to_image"),
) -> dict[str, RetrievalResult]:
    """Evaluate both directions of one source-text similarity matrix."""
    similarity = np.asarray(similarity, dtype=float)
    relevance = np.asarray(source_to_text_relevance, dtype=bool)
    if similarity.shape != relevance.shape:
        raise ValueError("similarity and relevance matrices must share shape")
    if len(direction_names) != 2 or direction_names[0] == direction_names[1]:
        raise ValueError("direction_names must contain two distinct names")
    return {
        direction_names[0]: evaluate_retrieval(similarity, relevance, recall_ks),
        direction_names[1]: evaluate_retrieval(similarity.T, relevance.T, recall_ks),
    }


def flatten_metrics(results: dict[str, RetrievalResult]) -> dict[str, dict[str, float]]:
    """Convert retrieval results into JSON-serializable metric dictionaries."""
    if len(results) != 2:
        raise ValueError("bidirectional results must contain exactly two directions")
    return {direction: result.metrics for direction, result in results.items()}
