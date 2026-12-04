"""Verify projector gradients, grouped splits and held-out retrieval."""

import numpy as np
import pytest

from projects.image_text_retrieval.alignment_training import (
    contrastive_loss_and_gradient, fit_projector, prepare_data, run_experiment,
)


def test_projector_gradient_matches_finite_difference():
    rng = np.random.RandomState(7)
    x, text, w = rng.randn(4, 3), rng.randn(4, 2), rng.randn(3, 2)
    _, gradient = contrastive_loss_and_gradient(x, text, w)
    for index in np.ndindex(w.shape):
        original = w[index]
        w[index] = original + 1e-6
        plus, _ = contrastive_loss_and_gradient(x, text, w)
        w[index] = original - 1e-6
        minus, _ = contrastive_loss_and_gradient(x, text, w)
        w[index] = original
        assert np.isclose(gradient[index], (plus - minus) / 2e-6, atol=1e-7)


def test_training_groups_and_selected_checkpoint():
    report, before, after = run_experiment()
    splits = [set(ids) for ids in report["split_image_indices"].values()]
    assert [len(ids) for ids in splits] == [12, 3, 3]
    assert set.union(*splits) == set(range(18))
    assert len(set.union(*splits)) == sum(map(len, splits))
    x, text, relevance, indices, images, captions = prepare_data()
    # Both captions of an image belong to that image's group, not random caption splits.
    for name, ids in indices.items():
        for i in ids:
            assert captions[2 * i].image_id == captions[2 * i + 1].image_id == images[i].image_id
    best = min(report["history"], key=lambda h: h["validation_loss"])
    assert report["selected_step"] == best["step"]
    assert report["parameter_change_norm"] > 0
    assert report["training_pairing"] == "one exact caption per image; square diagonal target"
    assert report["history"][-1]["train_loss"] < report["history"][0]["train_loss"]
    assert before.shape == after.shape == relevance.shape == (18, 36)
    for direction, queries, candidates in (("image_to_text", 3, 36), ("text_to_image", 6, 18)):
        metrics = report["test_after"][direction]
        assert metrics["query_count"] == queries and metrics["candidate_count"] == candidates
        assert metrics["recall_at_1"] > report["test_before"][direction]["recall_at_1"]


def test_test_features_cannot_affect_fitting_or_selection():
    x, text, _, splits, _, _ = prepare_data()
    train, val = splits["train"], splits["validation"]
    first = fit_projector(x[train], text[2 * train], x[val], text[2 * val], steps=30)
    x[splits["test"]] += 50
    for i in splits["test"]:
        text[2 * i:2 * i + 2] *= -1
    second = fit_projector(x[train], text[2 * train], x[val], text[2 * val], steps=30)
    assert np.array_equal(first[1], second[1])
    assert first[2:] == second[2:]


def test_rectangular_multi_positive_gradient_and_permutation_invariance():
    rng = np.random.RandomState(17)
    x, text, weight = rng.randn(2, 3), rng.randn(4, 2), rng.randn(3, 2)
    positives = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=bool)
    copies = [value.copy() for value in (x, text, weight, positives)]
    loss, gradient = contrastive_loss_and_gradient(x, text, weight, positive_mask=positives)
    for index in np.ndindex(weight.shape):
        original = weight[index]
        weight[index] = original + 1e-6
        plus, _ = contrastive_loss_and_gradient(x, text, weight, positive_mask=positives)
        weight[index] = original - 1e-6
        minus, _ = contrastive_loss_and_gradient(x, text, weight, positive_mask=positives)
        weight[index] = original
        assert gradient[index] == pytest.approx((plus - minus) / 2e-6, abs=1e-7)
    for before, after in zip(copies, (x, text, weight, positives)):
        np.testing.assert_array_equal(before, after)
    permutation = [2, 0, 3, 1]
    permuted_loss, permuted_gradient = contrastive_loss_and_gradient(
        x, text[permutation], weight, positive_mask=positives[:, permutation])
    assert permuted_loss == pytest.approx(loss)
    np.testing.assert_allclose(permuted_gradient, gradient, atol=1e-12)


def test_diagonal_target_remains_the_default_and_matches_original_loss():
    rng = np.random.RandomState(12)
    x, text, weight = rng.randn(3, 2), rng.randn(3, 2), rng.randn(2, 2)
    implicit = contrastive_loss_and_gradient(x, text, weight)
    explicit = contrastive_loss_and_gradient(x, text, weight, positive_mask=np.eye(3))
    assert implicit[0] == explicit[0]
    np.testing.assert_array_equal(implicit[1], explicit[1])
    raw = x @ weight
    visual = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    normalized_text = text / np.linalg.norm(text, axis=1, keepdims=True)
    scores = visual @ normalized_text.T / 0.2
    row = scores - scores.max(axis=1, keepdims=True)
    col = scores - scores.max(axis=0, keepdims=True)
    original = -0.5 * np.mean(np.diag(row - np.log(np.exp(row).sum(axis=1, keepdims=True)))
                              + np.diag(col - np.log(np.exp(col).sum(axis=0, keepdims=True))))
    assert implicit[0] == pytest.approx(original, abs=1e-12)


def test_multi_positive_targets_reject_missing_or_invalid_pairings():
    x, text, weight = np.eye(2), np.repeat(np.eye(2), 2, axis=0), np.eye(2)
    valid = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
    with pytest.raises(ValueError, match="explicit positive_mask"):
        contrastive_loss_and_gradient(x, text, weight)
    for invalid in (np.eye(2), np.zeros((2, 4)), valid * 2,
                    np.array([[1, 1, 1, 0], [0, 0, 0, 0]]),
                    np.array([[1, 1, 0, 0], [0, 0, 1, 0]])):
        with pytest.raises(ValueError):
            contrastive_loss_and_gradient(x, text, weight, positive_mask=invalid)
    for temperature in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            contrastive_loss_and_gradient(x, text, weight, temperature, valid)


def test_multi_positive_documentation_example_executes():
    from pathlib import Path
    import re

    path = (Path(__file__).resolve().parents[1]
            / "docs/07_multimodal_llm/extensions/multimodal_training_details.md")
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(), re.DOTALL)
    assert len(blocks) == 1
    namespace = {}
    exec(compile(blocks[0], str(path), "exec"), namespace)
    assert namespace["positive_mask"].shape == (2, 4)
    assert namespace["loss"] == pytest.approx(0.35328893876909, abs=1e-10)
    assert namespace["gradient"].shape == (2, 2)
    assert namespace["loss"] > np.log(2) / 2
