"""Keep system adoption tied to validation quality and actual storage scope."""

import numpy as np

from projects.image_text_retrieval.system_comparison import (
    adoption_decision, quantize_weight, run_comparison,
)


def test_int8_payload_and_error_bound():
    w = np.random.RandomState(3).normal(size=(8, 8))
    packed, scale = quantize_weight(w)
    assert packed.dtype == np.int8 and packed.nbytes == 64
    assert np.max(np.abs(packed.astype(float) * scale - w)) <= scale / 2 + 1e-12


def test_comparison_fixes_task_and_distinguishes_stored_and_runtime_bytes():
    report = run_comparison(repeats=2)
    base, compact = report["configs"].values()
    assert base["stored_weight_bytes"] == 512
    assert compact["stored_weight_bytes"] == 72
    assert compact["runtime_weight_array_bytes"] == base["runtime_weight_array_bytes"] == 512
    weights = report["weights"]
    restored = np.asarray(weights["candidate_int8"], dtype=np.int8).astype(float) * weights["candidate_scale"]
    assert np.isclose(np.linalg.norm(restored - weights["baseline_float64"]), compact["weight_error_norm"])
    for config in (base, compact):
        assert config["warm_batch_median_ms"] >= 0
        assert config["test"]["image_to_text"]["candidate_count"] == 36
        assert config["test"]["text_to_image"]["candidate_count"] == 18
    expected = adoption_decision(base["validation"], compact["validation"], 512, 72)
    assert report["selection"] == expected
    assert report["request_example"]["expected_image_id"] == report["request_example"]["returned_image_ids"][0]


def test_smaller_storage_does_not_override_a_quality_failure():
    baseline = {name: {"recall_at_1": 1.0} for name in ("image_to_text", "text_to_image")}
    candidate = {name: {"recall_at_1": 0.5} for name in baseline}
    assert not adoption_decision(baseline, candidate, 512, 72)["adopt"]
    assert adoption_decision(baseline, baseline, 512, 72)["adopt"]
