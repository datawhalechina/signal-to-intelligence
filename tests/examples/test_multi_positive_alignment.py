"""Run the tutorial's two-image, four-description alignment example."""

import numpy as np
import pytest


def test_multi_positive_documentation_example_executes(run_doc_example):
    result = run_doc_example(
        "07_multimodal_llm/extensions/multimodal_training_details.md",
        "images = np.eye(2)",
    )
    assert result["positive_mask"].shape == (2, 4)
    assert result["loss"] == pytest.approx(0.35328893876909, abs=1e-10)
    assert result["gradient"].shape == (2, 2)
    assert result["loss"] > np.log(2) / 2
