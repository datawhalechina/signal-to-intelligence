"""Offline image transformations and caption pipeline contracts, not BLIP scores."""
import json

import numpy as np
import pytest
from PIL import Image

from projects.image_text_retrieval.caption_generation import (
    MODEL_REVISION, DECODE, degraded_view, pixel_sha256, run_experiment,
)
from projects.image_text_retrieval.coco import build_manifest, sha256_file


@pytest.fixture
def gallery(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    source = {"licenses": [{"id": 4, "url": "https://creativecommons.org/licenses/by/2.0/"}],
              "images": [], "annotations": []}
    y, x = np.indices((24, 40))
    for identifier in (10, 20):
        pixels = np.stack(((x % 2)*255, (y % 2)*255, (x+y+identifier) % 256), axis=2).astype('uint8')
        name = f"{identifier:012d}.jpg"
        Image.fromarray(pixels).save(images / name)
        source["images"].append(dict(id=identifier, file_name=name, license=4))
        for offset in range(5):
            source["annotations"].append(dict(id=identifier*10+offset, image_id=identifier,
                                               caption=f"reference {identifier} {offset}"))
    annotations, path = tmp_path / "annotations.json", tmp_path / "manifest.json"
    annotations.write_text(json.dumps(source))
    path.write_text(json.dumps(build_manifest(annotations, images, limit=2)))
    return path, images


class FakeCaptioner:
    metadata = {"kind": "offline fixture, not pretrained model"}

    def __init__(self):
        self.calls = []

    def caption(self, image):
        self.calls.append((image.size, pixel_sha256(image)))
        return dict(caption="fixture original" if len(self.calls) % 2 else "fixture degraded",
                    token_ids=[1, 2], seconds=0.0)


def test_generation_keeps_references_out_of_model_inputs_and_preserves_sources(gallery, tmp_path):
    path, images = gallery
    before = {p.name: sha256_file(p) for p in images.iterdir()}
    fake = FakeCaptioner()
    report = run_experiment(path, images, fake, limit=2, long_edge=8,
                            save_degraded_dir=tmp_path / "views")
    assert [row["image_id"] for row in report["samples"]] == [10, 20]
    assert len(fake.calls) == 4
    assert report["observations"]["changed_caption_count"] == 2
    assert "not quality" in report["observations"]["scope"]
    for row in report["samples"]:
        assert row["reduced_size"] == [8, 4]
        assert len(row["references"]) == 5
        original, low = row["conditions"]["original"], row["conditions"]["low_detail"]
        assert original["input_size"] == low["input_size"] == [40, 24]
        assert original["pixel_sha256"] != low["pixel_sha256"]
        assert original["review_status"] == low["review_status"] == "not_reviewed"
        assert "saved_png_sha256" in low
    assert before == {p.name: sha256_file(p) for p in images.iterdir()}


def test_degradation_is_deterministic_preserves_input_and_handles_small_images():
    image = Image.fromarray(np.arange(30*50*3, dtype='uint8').reshape(30, 50, 3))
    before = pixel_sha256(image)
    first, size = degraded_view(image, 10)
    second, _ = degraded_view(image, 10)
    assert size == (10, 6) and first.size == image.size
    assert pixel_sha256(first) == pixel_sha256(second)
    assert pixel_sha256(image) == before
    small = Image.new("L", (2, 1), 128)
    result, size = degraded_view(small, 32)
    assert size == (2, 1) and result.mode == "RGB"


@pytest.mark.parametrize("edge", [0, -1, True, 2.5])
def test_invalid_edge_rejected(edge):
    with pytest.raises(ValueError):
        degraded_view(Image.new("RGB", (10, 10)), edge)


@pytest.mark.parametrize("limit", [0, -1, 3, True, 1.5])
def test_invalid_limit_rejected_before_generation(gallery, limit):
    fake = FakeCaptioner()
    with pytest.raises(ValueError):
        run_experiment(*gallery, fake, limit=limit)
    assert not fake.calls


def test_invalid_caption_and_existing_view_rejected(gallery, tmp_path):
    class Empty(FakeCaptioner):
        def caption(self, image):
            return {"caption": " "}
    with pytest.raises(ValueError, match="nonempty"):
        run_experiment(*gallery, Empty(), limit=1)
    directory = tmp_path / "views"
    run_experiment(*gallery, FakeCaptioner(), limit=1, save_degraded_dir=directory)
    saved = directory / "000000000010.png"
    before = sha256_file(saved)
    with pytest.raises(FileExistsError):
        run_experiment(*gallery, FakeCaptioner(), limit=1, save_degraded_dir=directory)
    assert sha256_file(saved) == before


def test_model_revision_and_decode_are_fixed():
    assert MODEL_REVISION == "a0ad1e4f8184ed95d6f80053778ca5b33aa31f5f"
    assert DECODE == dict(do_sample=False, num_beams=1, max_new_tokens=32, min_length=0)


def test_generation_evidence_is_routed_without_claiming_global_quality():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    for name in ("projects/image_text_retrieval/README.md", "docs/07_multimodal_llm/03_multimodal_architecture.md",
                 "docs/07_multimodal_llm/05_applications.md", "docs/07_multimodal_llm/06_case_studies.md"):
        assert "CAPTION_GENERATION.md" in (root / name).read_text()
    report = (root / "projects/image_text_retrieval/CAPTION_GENERATION.md").read_text()
    assert "3/10" in report and "20 条生成" in report
    assert "不作为未见数据泛化证据" in report
    assert "不自动给“幻觉率”" in report
    assert "真实权重生成与人工复核尚待完成" not in report
    assert "参考描述不送入模型" in report
