"""Check attention windows, document packing and score thresholds."""

from pathlib import Path
import re

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


def run_example(relative, monkeypatch, window=None):
    monkeypatch.chdir(ROOT)
    path = DOCS / relative
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.DOTALL)
    assert len(blocks) == 1
    code = blocks[0]
    if window is not None:
        assert "n, window = 6, 2" in code
        code = code.replace("n, window = 6, 2", f"n, window = 6, {window}")
    scope = {}
    exec(compile(code, str(path), "exec"), scope)
    return scope


ATTENTION = "04_transformer/extensions/attention_variants.md"
PACKING = "05_llm_basics/extensions/llm_training_details.md"


def test_attention_connections_outputs_and_value_influence(monkeypatch):
    s = run_example(ATTENTION, monkeypatch)
    records = s["records"]
    assert [records[k]["connections"] for k in ("full", "causal", "local")] == [36, 21, 11]
    np.testing.assert_allclose(records["full"]["output"].ravel(), 3.5)
    np.testing.assert_allclose(records["causal"]["output"].ravel(), [1, 1.5, 2, 2.5, 3, 3.5])
    np.testing.assert_allclose(records["local"]["output"].ravel(), [1, 1.5, 2.5, 3.5, 4.5, 5.5])
    for name, record in records.items():
        assert record["weights"].shape == (s["n"], s["n"])
        np.testing.assert_allclose(record["weights"].sum(axis=1), 1)
        assert np.all(record["weights"][~s["keeps"][name]] == 0)
        np.testing.assert_allclose(record["changed"] - record["output"],
                                   12 * record["weights"][:, :1])
    local = records["local"]
    np.testing.assert_allclose(local["changed"][2:], local["output"][2:])
    np.testing.assert_array_equal(s["v"].ravel(), np.arange(1, 7))


@pytest.mark.parametrize("window,connections", [(1, 6), (6, 21)])
def test_local_window_extremes(monkeypatch, window, connections):
    s = run_example(ATTENTION, monkeypatch, window)
    local = s["records"]["local"]
    assert local["connections"] == connections
    expected = s["v"] if window == 1 else s["records"]["causal"]["output"]
    np.testing.assert_allclose(local["output"], expected)


def test_packing_separates_attention_and_target_boundaries(monkeypatch):
    s = run_example(PACKING, monkeypatch)
    assert s["causal"].sum() == 36 and s["allowed"].sum() == 21
    np.testing.assert_array_equal(s["shifted_targets"], [12, 13, -100, 22, 23, 24, 25, -100])
    assert s["loss_mask"].sum() == 6
    assert not s["allowed"][3:, :3].any()
    assert not np.triu(s["allowed"], 1).any()
    assert s["allowed"].diagonal().all()  # No fully masked softmax row.
    assert s["allowed"][2, :3].all() and not s["loss_mask"][2]
    assert s["allowed"][3].sum() == 1 and s["loss_mask"][3]
    np.testing.assert_array_equal(s["position"], [0, 1, 2, 0, 1, 2, 3, 4])
    assert np.isneginf(s["attention_mask"][~s["allowed"]]).all()


def test_scoring_threshold_exercise_keeps_the_continuous_values(load_code_module):
    module = load_code_module("code/ch05_llm_basics/scaling_laws.py")
    result = module.run_experiment()
    quality = result["latent_quality"].copy()
    original = np.array([(q >= np.linspace(0.25, 0.85, 9)).mean() for q in quality])
    harder = np.array([(q >= np.linspace(0.35, 0.95, 9)).mean() for q in quality])
    np.testing.assert_allclose(original, result["discrete_accuracy"])
    np.testing.assert_array_equal(quality, result["latent_quality"])
    assert (harder <= original).all() and (harder < original).any()
