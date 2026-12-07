"""Tests for the image-text retrieval evaluation contract and project baseline."""

from pathlib import Path
import re

import numpy as np

from projects.image_text_retrieval.evaluate import (
    evaluate_bidirectional,
    evaluate_retrieval,
)
from projects.image_text_retrieval.data import build_dataset
from projects.image_text_retrieval.main import run_experiment, serializable_summary


def test_retrieval_metrics_support_multiple_positive_captions():
    scores = np.array(
        [
            [0.9, 0.8, 0.1, 0.0],
            [0.1, 0.2, 0.9, 0.8],
        ]
    )
    relevance = np.array(
        [
            [True, True, False, False],
            [False, False, True, True],
        ]
    )

    result = evaluate_retrieval(scores, relevance, recall_ks=(1, 2))

    assert result.metrics["recall_at_1"] == 1.0
    assert result.metrics["recall_at_2"] == 1.0
    assert result.metrics["mrr"] == 1.0
    assert np.array_equal(result.first_relevant_ranks, [1, 1])


def test_bidirectional_contract_uses_transposed_relevance():
    scores = np.array([[0.9, 0.8, 0.1], [0.2, 0.3, 0.95]])
    relevance = np.array([[True, True, False], [False, False, True]])

    results = evaluate_bidirectional(scores, relevance, recall_ks=(1, 2))

    assert results["image_to_text"].metrics["recall_at_1"] == 1.0
    assert results["text_to_image"].metrics["recall_at_1"] == 1.0
    assert results["image_to_text"].metrics["query_count"] == 2.0
    assert results["text_to_image"].metrics["query_count"] == 3.0


def test_retrieval_contract_rejects_queries_without_positive_candidates():
    scores = np.ones((2, 3))
    relevance = np.array([[True, False, False], [False, False, False]])

    with np.testing.assert_raises(ValueError):
        evaluate_retrieval(scores, relevance)


def test_synthetic_dataset_has_two_captions_per_image():
    images, captions, relevance = build_dataset()

    assert len(images) == 18
    assert len(captions) == 36
    assert relevance.shape == (18, 36)
    assert np.all(np.count_nonzero(relevance, axis=1) == 2)
    assert np.all(np.count_nonzero(relevance, axis=0) == 1)
    assert {caption.style for caption in captions} == {"exact", "paraphrase"}


def test_full_representation_beats_coarse_and_random_baselines():
    result = run_experiment(seed=42)
    baselines = result["baselines"]
    full = baselines["full_attributes"]
    coarse = baselines["coarse_without_shape"]
    random = baselines["random"]

    assert full["metrics"]["image_to_text"]["recall_at_1"] == 1.0
    assert full["metrics"]["text_to_image"]["recall_at_1"] == 1.0
    assert coarse["metrics"]["image_to_text"]["recall_at_1"] < 0.5
    assert coarse["metrics"]["text_to_image"]["recall_at_1"] < 0.5
    assert full["hard_negative_margin"] > coarse["hard_negative_margin"]
    assert random["metrics"]["image_to_text"]["mrr"] < full["metrics"]["image_to_text"]["mrr"]


def test_pairing_errors_are_reported_and_reduce_text_retrieval():
    result = run_experiment(seed=42, mismatch_count=6)
    full = result["baselines"]["full_attributes"]["metrics"]["text_to_image"]
    corrupted = result["baselines"]["full_with_pairing_errors"]
    summary = serializable_summary(result)

    assert len(summary["mismatched_caption_ids"]) == 6
    assert corrupted["metrics"]["text_to_image"]["recall_at_1"] < full["recall_at_1"]
    assert corrupted["image_to_text_error_count"] > 0
    assert summary["data_kind"] == "synthetic_colored_shapes"


def test_documented_pairing_experiment_changes_only_the_corrupted_baseline():
    readme = Path(__file__).resolve().parents[2] / "projects/image_text_retrieval/README.md"
    command = re.search(r"^python -m projects\.image_text_retrieval\.main --mismatch-count (\d+)",
                        readme.read_text(), re.M)
    assert command is not None
    count = int(command[1])
    default = run_experiment()
    changed = run_experiment(mismatch_count=count)
    assert len(changed["mismatched_caption_indices"]) == count
    assert changed["baselines"]["full_attributes"] == default["baselines"]["full_attributes"]
    assert changed["baselines"]["full_with_pairing_errors"] != default["baselines"]["full_with_pairing_errors"]
