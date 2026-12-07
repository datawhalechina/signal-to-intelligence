"""Offline worksheet preparation; never manufacture independent human judgments."""

import copy
import json
from pathlib import Path

from PIL import Image
import pytest

from projects.image_text_retrieval.caption_generation import pixel_sha256
from projects.image_text_retrieval.prepare_caption_review import build_cases, render_review, write_packet


@pytest.fixture
def inputs():
    rows, workload = [], []
    for identifier in (10, 20):
        for condition in ("original", "low_detail"):
            image = Image.new("RGB", (8, 6), (identifier, 15 if condition == "original" else 25, 30))
            workload.append(dict(image_id=identifier, condition=condition, image=image,
                                 expected=dict(pixel_sha256=pixel_sha256(image))))
            rows.append(dict(image_id=identifier, condition=condition,
                baseline_caption="a <bear> & grass", candidate_caption="a bear",
                baseline_stable=True, candidate_stable=True))
    return dict(inputs=rows), workload


def test_cases_keep_first_ids_and_blank_verdicts(inputs):
    comparison, workload = inputs
    before = copy.deepcopy(comparison)
    cases, key, _ = build_cases(comparison, workload, limit=1)
    assert comparison == before
    assert [c["image_id"] for c in cases] == [10, 10]
    assert [c["condition"] for c in cases] == ["low_detail", "original"]
    for case, mapping in zip(cases, key):
        assert case["review_status"] == "pending"
        assert {c["label"] for c in case["captions"]} == {"A", "B"}
        assert set(mapping["labels"].values()) == {"float32", "dynamic-int8"}
        assert all(c["claims"][0]["verdict"] is None for c in case["captions"])
    assert build_cases(comparison, workload, limit=1)[0:2] == (cases, key)


@pytest.mark.parametrize("change", ["duplicate", "missing", "unstable", "missing_condition", "bad_limit"])
def test_bad_selection_or_unstable_output_rejected(inputs, change):
    comparison, workload = inputs
    limit = 1
    if change == "duplicate":
        comparison["inputs"].append(comparison["inputs"][0])
    elif change == "missing":
        comparison["inputs"].pop()
    elif change == "unstable":
        comparison["inputs"][0]["candidate_stable"] = False
    elif change == "missing_condition":
        comparison["inputs"] = [r for r in comparison["inputs"] if r["condition"] == "original"]
        workload = [r for r in workload if r["condition"] == "original"]
    else:
        limit = 3
    with pytest.raises(ValueError):
        build_cases(comparison, workload, limit=limit)


def test_packet_separates_private_mapping_and_preserves_view_pixels(inputs, tmp_path):
    cases, key, views = build_cases(*inputs, limit=1)
    folder = tmp_path / "packet"
    write_packet(folder, cases, key, views, dict(source="fixture"), seed=42)
    public = folder / "review"
    responses = json.loads((public / "responses.json").read_text())
    assert responses["review_status"] == "pending"
    assert responses["reviewer"] is None and responses["reviewed_at"] is None
    assert (folder / "private_key.json").is_file()
    assert not (public / "private_key.json").exists()
    page = (public / "review.html").read_text()
    assert "&lt;bear&gt; &amp; grass" in page
    assert "float32" not in page and "dynamic-int8" not in page
    for case in cases:
        with Image.open(public / case["image"]) as image:
            assert pixel_sha256(image) == views[case["image_id"], case["condition"]]["expected"]["pixel_sha256"]
    with pytest.raises(FileExistsError):
        write_packet(folder, cases, key, views, {}, seed=42)


def test_tutorial_entrypoints_lead_to_the_image_text_project():
    root = Path(__file__).resolve().parents[2]
    readme = (root / "README.md").read_text(encoding="utf-8")
    homepage = (root / "docs/index.md").read_text(encoding="utf-8")
    overview = (root / "projects/README.md").read_text(encoding="utf-8")
    assert "](projects/README.md)" in readme
    assert "](image_text_retrieval/README.md)" in overview
    assert "](image_text_retrieval/README.md#generation-route)" in overview
    assert "](../projects/image_text_retrieval/README.md)" in homepage


def test_caption_review_docs_distinguish_guided_observation_from_independent_review():
    root = Path(__file__).resolve().parents[2]
    project = (root / "projects/image_text_retrieval/README.md").read_text()
    assert "](AUTOMATIC_CAPTION_CHECKS.md)" in project
    assert "未检查事实不自动算通过" in project
    assert "完全独立的人工复核仍待完成" in (root / "projects/image_text_retrieval/CAPTION_REVIEW.md").read_text()
    assert "](CAPTION_REVIEW_RESULTS.md)" in project
