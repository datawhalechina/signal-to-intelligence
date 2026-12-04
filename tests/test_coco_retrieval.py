"""Offline fixtures check COCO contracts; no claimed pretrained-model scores."""

import json

import numpy as np
import pytest

from projects.image_text_retrieval.coco import (
    build_manifest,
    load_manifest,
    select_images,
    sha256_file,
)
from projects.image_text_retrieval.prepare_coco import prepare_dataset
from projects.image_text_retrieval.real_retrieval import (
    MODEL_REVISION,
    evaluate_embeddings,
    run_experiment,
)


@pytest.fixture
def coco_fixture(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    annotations = {
        "licenses": [
            {"id": 4, "name": "Attribution", "url": "http://creativecommons.org/licenses/by/2.0/"},
            {
                "id": 5,
                "name": "Attribution-ShareAlike",
                "url": "http://creativecommons.org/licenses/by-sa/2.0/",
            },
            {
                "id": 2,
                "name": "NonCommercial",
                "url": "http://creativecommons.org/licenses/by-nc/2.0/",
            },
        ],
        "images": [],
        "annotations": [],
    }
    for identifier, license_id in ((30, 5), (10, 4), (1, 2)):
        name = f"{identifier:012d}.jpg"
        # Bytes stand in only for hash tests; no image decoding or CLIP inference here.
        (images / name).write_bytes(f"fixture-{identifier}".encode())
        annotations["images"].append(
            {
                "id": identifier,
                "file_name": name,
                "license": license_id,
                "flickr_url": f"https://example.org/{identifier}",
            }
        )
        for index in range(5):
            annotations["annotations"].append(
                {
                    "id": identifier * 10 + index,
                    "image_id": identifier,
                    "caption": f"caption {identifier} version {index}",
                }
            )
    path = tmp_path / "captions_val2017.json"
    path.write_text(json.dumps(annotations), encoding="utf-8")
    return path, images, tmp_path / "manifest.json"


def test_coco_selection_is_fixed_license_filtered_and_multi_caption(coco_fixture):
    annotations, images, output = coco_fixture
    manifest = prepare_dataset(annotations, images, output, limit=2)
    assert [item["id"] for item in manifest["images"]] == [10, 30]
    loaded, paths, texts, relevance = load_manifest(output, images)
    assert loaded == manifest
    assert len(paths) == 2 and len(texts) == 10
    assert relevance.shape == (2, 10)
    np.testing.assert_array_equal(relevance.sum(axis=1), [5, 5])
    np.testing.assert_array_equal(relevance.sum(axis=0), np.ones(10))
    assert manifest["annotation_sha256"] == sha256_file(annotations)
    assert prepare_dataset(annotations, images, output, limit=2) == manifest


def test_coco_rejects_annotation_and_image_tampering(coco_fixture):
    annotations, images, output = coco_fixture
    with pytest.raises(ValueError, match="annotation SHA"):
        select_images(annotations, limit=2, expected_sha256="0" * 64)
    prepare_dataset(annotations, images, output, limit=2)
    (images / "000000000010.jpg").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_manifest(output, images)
    with pytest.raises(ValueError, match="different frozen manifest"):
        prepare_dataset(annotations, images, output, limit=2)


def test_coco_requires_explicit_download_and_preserves_existing_files(coco_fixture):
    annotations, images, output = coco_fixture
    missing = images / "000000000010.jpg"
    missing.unlink()
    calls = []

    def fetch(url):
        calls.append(url)
        return b"downloaded fixture"

    with pytest.raises(FileNotFoundError, match="download-images"):
        prepare_dataset(annotations, images, output, limit=2, fetch=fetch)
    assert calls == []
    old = (images / "000000000030.jpg").read_bytes()
    prepare_dataset(annotations, images, output, limit=2, download_images=True, fetch=fetch)
    assert calls == ["https://s3.amazonaws.com/images.cocodataset.org/val2017/000000000010.jpg"]
    assert (images / "000000000030.jpg").read_bytes() == old


@pytest.mark.parametrize("mutation", ["path", "caption_id", "dangling", "license"])
def test_coco_rejects_invalid_metadata(coco_fixture, mutation):
    annotations, images, _ = coco_fixture
    data = json.loads(annotations.read_text())
    if mutation == "path":
        data["images"][0]["file_name"] = "../escape.jpg"
    elif mutation == "caption_id":
        data["annotations"][1]["id"] = data["annotations"][0]["id"]
    elif mutation == "dangling":
        data["annotations"][0]["image_id"] = 999
    else:
        data["licenses"][0]["url"] = "https://example.org/not-a-cc-license"
    annotations.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        build_manifest(annotations, images, limit=2)


def test_coco_rejects_duplicate_image_content(coco_fixture):
    annotations, images, _ = coco_fixture
    (images / "000000000010.jpg").write_bytes((images / "000000000030.jpg").read_bytes())
    with pytest.raises(ValueError, match="duplicate image content"):
        build_manifest(annotations, images, limit=2)


def test_real_gallery_uses_shared_metrics_without_diagonal_assumption(coco_fixture):
    annotations, images, output = coco_fixture
    prepare_dataset(annotations, images, output, limit=2)

    class FixtureEncoder:
        metadata = {"kind": "test_fixture_not_pretrained_model"}

        def encode(self, paths, captions, batch_size):
            assert len(paths) == 2 and len(captions) == 10
            return np.eye(2), np.repeat(np.eye(2), 5, axis=0), {"scope": "test only"}

    result = run_experiment(output, images, FixtureEncoder())
    assert result["encoder"]["kind"] == "test_fixture_not_pretrained_model"
    assert result["config"]["caption_count"] == 10
    for metrics in result["baselines"]["pretrained_encoder"].values():
        assert metrics["recall_at_1"] == 1
        assert metrics["map"] == 1
    assert len(MODEL_REVISION) == 40
    relevance = np.repeat(np.eye(2, dtype=bool), 5, axis=1)
    _, ranked, _ = evaluate_embeddings(np.eye(2), np.repeat(np.eye(2)[::-1], 5, axis=0), relevance)
    assert ranked["text_to_image"].metrics["recall_at_1"] == 0


def test_real_gallery_rejects_wrong_encoder_counts():
    with pytest.raises(ValueError, match="row counts"):
        evaluate_embeddings(np.eye(2), np.eye(2), np.ones((2, 10), dtype=bool))
