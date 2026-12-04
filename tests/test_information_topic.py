"""Check the discrete probability examples without claiming model results."""
from pathlib import Path
import re

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOPIC = ROOT / "docs/05_llm_basics/extensions/information_theory_basics.md"


@pytest.fixture
def scope():
    blocks = re.findall(r"```python\n(.*?)```", TOPIC.read_text(), re.DOTALL)
    assert len(blocks) == 1
    result = {}
    exec(compile(blocks[0], str(TOPIC), "exec"), result)
    return result


def test_coding_costs_and_units(scope):
    cost = scope["coding_cost"]
    p = [0.5, 0.25, 0.25]
    before = p[:]
    np.testing.assert_allclose(cost(p, p), [1.5, 1.5, 0])
    np.testing.assert_allclose(cost(p, [1/3]*3), [1.5, np.log2(3), np.log2(3)-1.5])
    assert p == before
    assert np.isclose(2**1.75, np.exp(1.75*np.log(2)))
    assert cost([1, 0], [1, 0]) == (0, 0, 0)
    assert np.isinf(cost([1, 0], [0, 1])[1:]).all()


@pytest.mark.parametrize("values", [[], [[0.5, 0.5]], [0.2, 0.2], [-1, 2],
                                    [np.nan, 1], [np.inf, 0]])
def test_invalid_probabilities_rejected(scope, values):
    with pytest.raises(ValueError):
        scope["coding_cost"](values, values)


def test_support_and_pairing(scope):
    with pytest.raises(ValueError):
        scope["coding_cost"]([1], [0.5, 0.5])
    paired, shuffled = scope["paired"], scope["shuffled"]
    np.testing.assert_allclose(paired.sum(axis=0), shuffled.sum(axis=0))
    np.testing.assert_allclose(paired.sum(axis=1), shuffled.sum(axis=1))
    np.testing.assert_allclose(scope["pairing_information"](paired), [0, 1])
    np.testing.assert_allclose(scope["pairing_information"](shuffled), [1, 0])


def test_title_and_positioning_consistent():
    title = "从信号到智能：写给工程师的大模型教程"
    for name in ("README.md", "docs/index.md", "docs/.vitepress/config.mts"):
        assert title in (ROOT / name).read_text()
    text = TOPIC.read_text()
    assert not text.startswith("# 5.0")
    assert 'id="_5-0-信息论基础"' in text
    for phrase in ("时间同步", "空间配准", "语义对应", "数据的无损编码", "任务表示", "模型状态"):
        assert phrase in text
