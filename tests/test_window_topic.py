"""Run the window topic examples and check the stated measurement scope."""
from pathlib import Path
import re

import numpy as np
import pytest

TOPIC = Path(__file__).resolve().parents[1] / "docs/01_dsp/extensions/advanced_topics.md"


@pytest.fixture
def example():
    blocks = re.findall(r"```python\n(.*?)```", TOPIC.read_text(), re.DOTALL)
    assert len(blocks) == 2
    scope = {}
    for block in blocks:
        exec(compile(block, str(TOPIC), "exec"), scope)
    return scope


def test_default_window_measurements(example):
    expected = {"rectangular": (3.625, -31.4987566841), "hann": (5.875, -70.1326581065),
                "hamming": (5.25, -48.6585330812), "blackman": (6.625, -78.0267440968)}
    for name, result in expected.items():
        np.testing.assert_allclose(example["measurements"][name], result, atol=1e-8)
    assert example["n"] == 256 and example["fs"] == 1024


def test_normalization_is_scale_invariant(example):
    phase = np.exp(2j*np.pi*(example["f_strong"]-example["f_target"])*example["t"])
    for w in example["windows"].values():
        np.testing.assert_allclose(abs(np.sum(w*phase))/w.sum(),
                                   abs(np.sum(7*w*phase))/(7*w.sum()))
        assert np.isclose(abs(np.sum(w))/w.sum(), 1)


def test_average_kernel_changes_edge_not_plateau(example):
    x = example["x"]
    before = x.copy()
    short = np.convolve(x, np.ones(3)/3, mode="same")
    long = np.convolve(x, np.ones(9)/9, mode="same")
    assert short[12] == 0 and long[12] > 0
    np.testing.assert_allclose([short[32], long[32]], 1)
    np.testing.assert_array_equal(x, before)


def test_topic_keeps_primary_definitions_and_measurement_scope_clear():
    text = TOPIC.read_text()
    for phrase in ("不是整个旁瓣的峰值", "不增加观测长度", "这里没有给出检测率",
                   "并不提供这里的强弱频率对照", "../04_time_freq.md", "../03_filters.md"):
        assert phrase in text
