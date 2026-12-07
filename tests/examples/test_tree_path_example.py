"""Execute the self-contained tree path example."""
from copy import deepcopy
from pathlib import Path
import re

import pytest

TOPIC = Path(__file__).resolve().parents[2] / "docs/02_optimization/extensions/tree_data_structures.md"


@pytest.fixture
def example():
    blocks = re.findall(r"```python\n(.*?)```", TOPIC.read_text(), re.DOTALL)
    assert len(blocks) == 1
    scope = {}
    exec(compile(blocks[0], str(TOPIC), "exec"), scope)
    return scope["predict_path"], scope["tree"]


@pytest.mark.parametrize("sample,value,path", [
    ([4.9, 9], "A", ((0, 5.0, "left"),)),
    ([5.0, 9], "A", ((0, 5.0, "left"),)),
    ([6, 2.9], "C", ((0, 5.0, "right"), (1, 3.0, "left"))),
    ([6, 3.0], "C", ((0, 5.0, "right"), (1, 3.0, "left"))),
    ([6, 3.1], "B", ((0, 5.0, "right"), (1, 3.0, "right"))),
])
def test_paths_and_thresholds(example, sample, value, path):
    predict, tree = example
    before_tree, before_sample = deepcopy(tree), sample[:]
    assert predict(tree, sample) == (value, path)
    assert tree == before_tree
    assert sample == before_sample


def test_leaf_and_changed_threshold(example):
    predict, tree = example
    assert predict({"type": "leaf", "value": 0}, []) == (0, ())
    changed = deepcopy(tree)
    changed["threshold"] = 6.0
    assert predict(changed, [6, 4]) == ("A", ((0, 6.0, "left"),))
    assert predict(tree, [6, 4])[0] == "B"
