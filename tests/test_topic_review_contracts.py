"""Verify the selected topic boundaries and execute the documented RRF example."""
from copy import deepcopy
from pathlib import Path
import re

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"


@pytest.fixture
def fuse():
    path = DOCS / "06_llm_applications/extensions/rag_advanced.md"
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(), re.DOTALL)
    assert len(blocks) == 1
    scope = {}
    exec(compile(blocks[0], str(path), "exec"), scope)
    return scope["fuse_ranks"]


def test_rank_fusion_missing_candidates_and_input_preservation(fuse):
    rankings = [["A", "B"], ["B", "C"]]
    before = deepcopy(rankings)
    ranked, scores = fuse(rankings)
    assert ranked == ["B", "A", "C"]
    assert scores["B"] == pytest.approx(1/62 + 1/61)
    assert scores["A"] == pytest.approx(1/61)
    assert scores["C"] == pytest.approx(1/62)
    assert rankings == before


def test_ties_empty_inputs_and_one_based_rank(fuse):
    assert fuse([]) == ([], {})
    assert fuse([[], []]) == ([], {})
    ranked, scores = fuse([["B"], ["A"]], c=1)
    assert ranked == ["A", "B"]
    assert scores == {"B": 0.5, "A": 0.5}


@pytest.mark.parametrize("c", [True, 0, -1, float("inf"), float("nan"), "60"])
def test_invalid_fusion_parameters(fuse, c):
    with pytest.raises(ValueError):
        fuse([["A"]], c=c)


@pytest.mark.parametrize("ranking", [["A", "A"], [""], [1]])
def test_invalid_document_ids(fuse, ranking):
    with pytest.raises(ValueError):
        fuse([ranking])


def test_topics_keep_their_own_evidence_not_shared_checklists():
    theory = (DOCS / "03_deep_learning_fast/extensions/deep_learning_theory.md").read_text()
    rag = (DOCS / "06_llm_applications/extensions/rag_advanced.md").read_text()
    hardware = (DOCS / "08_llm_engineering/extensions/hardware_acceleration_and_conversion.md").read_text()
    serving = (DOCS / "08_llm_engineering/extensions/operations_research_serving.md").read_text()
    assert "独立于训练数据 D" in theory
    assert "不直接套用于分类交叉熵" in theory
    assert "将上述理论判断与实验记录对照" in theory
    assert "开发/验证查询" in rag and "测试查询不用于调整" in rag
    assert "融合不能补授权限" in rag
    assert "校准数据与最终测试分开" in hardware
    assert "../04_evaluation_benchmark.md" in hardware
    assert "转换产物、实际输出和误差结果作为完成依据" in hardware
    assert "转换验收完成" in hardware
    assert "CPU 回退" in hardware
    assert "到达过程" in serving and "服务配置增量" in serving
