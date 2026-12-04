"""Execute the self-contained tree path example."""
from copy import deepcopy
from pathlib import Path
import re

import pytest

TOPIC = Path(__file__).resolve().parents[1] / "docs/02_optimization/extensions/tree_data_structures.md"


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


def test_topic_owns_paths_not_training():
    text = TOPIC.read_text()
    assert "find_best_split" not in text
    assert "def build_tree" not in text
    assert "../07_decision_trees_random_forest.md" in text
    assert "decision_tree_random_forest.py" in text
    assert "O(d²)" in text
    for anchor in ("扩展-树数据结构基础", "树的基本概念", "什么是树", "决策树的树结构",
                   "树的遍历与预测", "预测过程", "树的遍历方法", "二叉树", "二叉树的定义",
                   "决策树与二叉树", "树的复杂度分析", "构建树的时间复杂度", "查询树的时间复杂度",
                   "空间复杂度", "树的递归实现", "节点定义", "递归构建", "递归预测", "树的剪枝",
                   "为什么需要剪枝", "剪枝方法", "相关资源", "文件位置", "相关主文档",
                   "相关扩展文档", "代码实验", "后续阅读建议"):
        assert f'id="{anchor}"' in text or "{#" + anchor + "}" in text
