"""Check the allocation example and distinguish models from serving evidence."""

from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1] / "docs"
BASIC = ROOT / "02_optimization/extensions/operations_research_basics.md"
SERVING = ROOT / "08_llm_engineering/extensions/operations_research_serving.md"


@pytest.fixture
def allocate():
    blocks = re.findall(r"```python\n(.*?)```", BASIC.read_text(), re.DOTALL)
    assert len(blocks) == 1
    namespace = {}
    exec(compile(blocks[0], str(BASIC), "exec"), namespace)
    return namespace["allocate_requests"]


@pytest.mark.parametrize("total,cap_a,cap_b", [
    (0, 60, 70), (30, 60, 70), (100, 60, 70), (130, 60, 70),
    (131, 60, 70), (50, 20, 60), (5, 0, 5), (5, 5, 0),
])
def test_allocation_example_obeys_capacity_and_minimizes_cost(allocate, total, cap_a, cap_b):
    result = allocate(total, cap_a, cap_b)
    if total > cap_a + cap_b:
        assert result is None
    else:
        a, b, cost = result
        assert a + b == total
        assert 0 <= a <= cap_a and 0 <= b <= cap_b
        # With costs 1 and 3, replacing a B request by A reduces cost by 2.
        assert a == min(total, cap_a)
        assert cost == a + 3 * b


def test_allocation_example_rejects_non_count_inputs(allocate):
    for args in ((-1, 2, 3), (2.5, 2, 3), (True, 2, 3), (1, -1, 3)):
        with pytest.raises(ValueError):
            allocate(*args)
    assert allocate() == (60, 40, 180)


def test_queueing_assumptions_are_not_presented_as_serving_measurements():
    basic = BASIC.read_text()
    serving = SERVING.read_text()
    for phrase in ("M/M/1", "泊松过程", "指数分布", r"\lambda<\mu",
                   "平均逗留时间", "不是 P95/P99 或 GPU 利用率的公式"):
        assert phrase in basic
    assert r"W=\frac1{\mu-\lambda}" in basic
    assert "实际输出长度" in serving and "到达过程" in serving
    assert "不静默丢弃超时请求" in serving
    assert r"q_{\mathrm{sat}}" in serving
    assert "不是单请求延迟的倒数" in serving
    assert "不是 SLO 达标概率" in serving
    assert "不是实测配置或副本数承诺" in serving
    assert "所需副本数 ≈ 峰值请求率 × 单请求平均服务时间" not in serving


def test_operations_topics_preserve_model_and_runtime_ownership():
    basic = BASIC.read_text()
    serving = SERVING.read_text()
    assert r"P(s'\mid s,a)" in basic
    assert r"0\leq\gamma<1" in basic
    assert "operations_research_serving.md" in basic
    assert "operations_research_basics.md" in serving
    assert "## 用固定样本检查路由" in serving
    assert "| Prompt cache |" not in basic
    assert "../03_cost_optimization.md" in serving
    assert "实测：" in serving and "估算：" in serving and "待测：" in serving
    assert "不包含已经完成的真实服务压测" in serving


def test_operations_topics_preserve_published_anchors():
    basic = BASIC.read_text()
    serving = SERVING.read_text()
    for text, anchors in (
        (basic, ("扩展-运筹学基础", "为什么需要运筹学视角", "资源分配-线性规划",
                 "离散决策-整数规划", "序列决策-动态规划", "排队论-吞吐、等待和服务率",
                 "约束优化-质量、成本、延迟的取舍", "和深度学习优化的区别", "和第-8-章的连接")),
        (serving, ("llm-serving-as-operations-research", "为什么需要运筹学视角",
                   "请求排队-延迟不只来自模型计算", "批处理调度-吞吐和延迟的交换",
                   "路由-把请求分给合适的模型", "缓存-用命中率换成本和延迟",
                   "容量规划-为峰值而不是平均值设计", "slo-与成本优化", "和第-8-章主线的关系")),
    ):
        for anchor in anchors:
            assert f'id="{anchor}"' in text or "{#" + anchor + "}" in text
