"""Offline interface checks; never fetch weights or require CUDA."""
from copy import deepcopy
import subprocess
import sys
import json
from pathlib import Path

import pytest

from projects.image_text_retrieval.generation_interface import check_interface


def observation():
    return dict(merger_input_shape=[1024, 1280], merger_output_shape=[256, 2048],
        visual_output_shape=[256, 2048], language_visual_shape=[256, 2048],
        language_visual_exact_match=True)


def test_interface_checks_actual_count_and_values():
    assert check_interface([1, 32, 32], 2, 1024, 256, observation()) == dict(
        encoder_positions=1024, language_visual_positions=256)
    for key in observation():
        bad = deepcopy(observation())
        if key == "language_visual_exact_match":
            bad[key] = False
        else:
            bad[key][0] -= 1
        with pytest.raises(ValueError):
            check_interface([1, 32, 32], 2, 1024, 256, bad)


@pytest.mark.parametrize("grid,merge,rows,count", [
    ([1, 31, 32], 2, 992, 248), ([0, 32, 32], 2, 0, 0),
    ([1, 32, 32], 0, 1024, 256), ([1, 32, 32], 2, 1023, 256),
    ([1, 32, 32], 2, 1024, 255)])
def test_bad_grid_or_processor_counts_rejected(grid, merge, rows, count):
    with pytest.raises(ValueError):
        check_interface(grid, merge, rows, count, observation())


def test_default_cli_does_not_load_or_download_model():
    result = subprocess.run([sys.executable, "-m", "projects.image_text_retrieval.generation_interface"],
                            capture_output=True, text=True, check=True)
    assert "no default download or inference" in result.stdout


def test_saved_processor_report_checks_counts_without_forward_claim():
    root = Path(__file__).resolve().parents[2]
    report = json.loads((root / "projects/image_text_retrieval/generation_processor_results.json").read_text())
    assert report["data_kind"] == "measured_qwen_processor_only"
    assert report["model_forward_executed"] is False
    t, h, w = report["image_grid_thw"]
    assert t*h*w == report["pixel_values_shape"][0] == 960
    assert t*h*w // report["spatial_merge_size"]**2 == report["image_placeholder_count"] == 240
    assert report["input_token_count"] == 273
    assert "output_text" not in report and "observed" not in report
    assert report["file_sha256"] and report["implementation_sha256"]


def test_saved_real_forward_report_verifies_actual_features():
    root = Path(__file__).resolve().parents[2]
    report = json.loads((root / "projects/image_text_retrieval/generation_interface_results.json").read_text())
    assert report["data_kind"] == "measured_qwen_single_image_interface"
    assert check_interface(report["image_grid_thw"], report["spatial_merge_size"],
        report["pixel_values_shape"][0], report["image_placeholder_count"],
        report["observed"]) == report["counts"]
    assert report["observed"]["language_input_shape"] == [1, 273, 2048]
    assert len(report["output_token_ids"]) == 24 and report["output_text"]
    assert report["review_status"] == "not_reviewed"
    assert report["environment"]["dtype"] == "bfloat16"
    for phase in ("memory_before", "memory_after"):
        m = report[phase]
        assert 0 < m["cuda_allocated_bytes"] <= m["cuda_peak_allocated_bytes"]
    assert "no latency benchmark" in report["scope"]
