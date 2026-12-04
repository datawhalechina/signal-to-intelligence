"""Offline contracts for separate-pool training, not pretrained model scores."""
from copy import deepcopy
import json

import numpy as np
import pytest

from projects.image_text_retrieval.coco import load_manifest, sha256_file
from projects.image_text_retrieval.prepare_coco import prepare_dataset
from projects.image_text_retrieval.real_alignment import (
    grouped_splits, train_and_evaluate, verify_pool,
)


@pytest.fixture
def pool(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    annotations = {"licenses": [{"id": 4, "url": "https://creativecommons.org/licenses/by/2.0/"}],
                   "images": [], "annotations": []}
    for i in range(1, 13):
        filename = f"{i:012d}.jpg"
        (images / filename).write_bytes(f"hash-fixture-{i}".encode())
        annotations["images"].append(dict(id=i, file_name=filename, license=4))
        for j in range(5):
            annotations["annotations"].append(dict(id=10*i+j, image_id=i, caption=f"image {i} text {j}"))
    source = tmp_path / "annotations.json"
    source.write_text(json.dumps(annotations))
    protected_path, pool_path = tmp_path / "protected.json", tmp_path / "pool.json"
    protected = prepare_dataset(source, images, protected_path, limit=2)
    manifest = prepare_dataset(source, images, pool_path, limit=8, exclude_manifest=protected_path)
    return source, images, protected_path, pool_path, protected, manifest


def test_protected_gallery_is_excluded_and_manifests_preserved(pool):
    source, images, path, pool_path, protected, manifest = pool
    assert [r["id"] for r in manifest["images"]] == list(range(3, 11))
    assert manifest["protected_manifest_sha256"] == sha256_file(path)
    assert manifest["selection"]["excluded_image_ids"] == [1, 2]
    verify_pool(manifest, protected, path)
    assert prepare_dataset(source, images, pool_path, limit=8, exclude_manifest=path) == manifest
    _, _, captions, relevance = load_manifest(pool_path, images)
    assert len(captions) == 40 and relevance.shape == (8, 40)
    np.testing.assert_array_equal(relevance.sum(axis=0), 1)


@pytest.mark.parametrize("field", ["id", "sha256"])
def test_overlap_rejected(pool, field):
    _, _, path, _, protected, manifest = pool
    bad = deepcopy(manifest)
    bad["images"][0][field] = protected["images"][0][field]
    with pytest.raises(ValueError, match="overlaps"):
        verify_pool(bad, protected, path)


def test_protected_file_identity_and_duplicate_bytes_checked(pool):
    source, images, path, pool_path, protected, manifest = pool
    bad = deepcopy(manifest)
    bad["protected_manifest_sha256"] = "wrong"
    with pytest.raises(ValueError, match="prepared"):
        verify_pool(bad, protected, path)
    (images / "000000000003.jpg").write_bytes((images / "000000000001.jpg").read_bytes())
    with pytest.raises(ValueError, match="overlap"):
        prepare_dataset(source, images, pool_path, limit=8, exclude_manifest=path)


def test_caption_id_overlap_rejected(pool):
    _, _, path, _, protected, manifest = pool
    bad = deepcopy(manifest)
    bad["images"][0]["captions"][0]["id"] = protected["images"][0]["captions"][0]["id"]
    with pytest.raises(ValueError, match="caption IDs"):
        verify_pool(bad, protected, path)


def test_grouping_is_deterministic_and_text_overlap_rejected(pool):
    manifest = pool[-1]
    first = grouped_splits(manifest, 2, 2)
    second = grouped_splits(manifest, 2, 2)
    assert [len(ids) for ids in first.values()] == [4, 2, 2]
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    bad = deepcopy(manifest)
    train, test = first["train"][0], first["test"][0]
    bad["images"][test]["captions"][0]["text"] = bad["images"][train]["captions"][0]["text"].upper()
    with pytest.raises(ValueError, match="caption text"):
        grouped_splits(bad, 2, 2)


def features():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(8, 4))
    text = np.repeat(x, 2, axis=0) + rng.normal(0, 0.05, size=(16, 4))
    relevance = np.arange(8)[:, None] == np.repeat(np.arange(8), 2)[None, :]
    splits = {"train": np.arange(4), "validation": np.arange(4, 6), "test": np.arange(6, 8)}
    return x, text, relevance, splits


def test_fit_and_selection_do_not_consult_test_and_inputs_are_unchanged():
    x, text, rel, splits = features()
    before = [a.copy() for a in (x, text, rel)]
    report, weight = train_and_evaluate(x, text, rel, splits, steps=5)
    for actual, original in zip((x, text, rel), before):
        np.testing.assert_array_equal(actual, original)
    x[6:] *= -2
    text[12:] = np.random.default_rng(22).normal(size=(4, 4))
    altered, altered_weight = train_and_evaluate(x, text, rel, splits, steps=5)
    assert report["history"] == altered["history"]
    assert report["selected_step"] == altered["selected_step"]
    np.testing.assert_array_equal(weight, altered_weight)
    assert report["selected_step"] == min(report["history"], key=lambda h:h["validation_loss"])["step"]
    metrics = report["test_metrics"]["identity_baseline"]
    assert metrics["image_to_text"]["candidate_count"] == 4
    assert metrics["text_to_image"]["candidate_count"] == 2
    assert len(report["test_rankings"]["identity_baseline"]["image_to_text"]["candidate_indices"]) == 2
    assert len(report["test_rankings"]["identity_baseline"]["text_to_image"]["candidate_indices"]) == 4


def test_step_zero_is_eligible_on_equal_validation_loss():
    _, _, rel, splits = features()
    report, weight = train_and_evaluate(np.ones((8, 4)), np.ones((16, 4)), rel, splits, steps=3)
    assert report["selected_step"] == 0
    np.testing.assert_array_equal(weight, np.eye(4))


@pytest.mark.parametrize("steps,lr", [(0, .1), (1.5, .1), (True, .1), (2, 0), (2, float('nan'))])
def test_invalid_training_settings(steps, lr):
    with pytest.raises(ValueError):
        train_and_evaluate(*features(), steps=steps, learning_rate=lr)


def test_overlapping_splits_and_ambiguous_ownership_rejected():
    x, text, rel, splits = features()
    splits["test"] = np.array([0, 7])
    with pytest.raises(ValueError, match="partition"):
        train_and_evaluate(x, text, rel, splits)
    x, text, rel, splits = features()
    rel[1, 0] = True
    with pytest.raises(ValueError, match="caption"):
        train_and_evaluate(x, text, rel, splits)


def test_real_training_entry_and_result_status_are_linked():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for path in ("projects/image_text_retrieval/README.md", "projects/README.md",
                 "docs/appendix/C_code_guide.md", "docs/07_multimodal_llm/01_vision_language.md",
                 "docs/07_multimodal_llm/extensions/multimodal_training_details.md"):
        text = (root / path).read_text()
        assert "REAL_ALIGNMENT.md" in text
        assert "真实特征训练待建设" not in text
    report = (root / "projects/image_text_retrieval/REAL_ALIGNMENT.md").read_text()
    assert "本实验没有显示检索收益" in report
    assert "262144" in report and "0.989333" in report
