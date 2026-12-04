"""Execute the bounded documentation example; do not invoke external tools."""

from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
TOPIC = ROOT / "docs/06_llm_applications/extensions/agent_advanced.md"


@pytest.fixture
def validate_search():
    text = TOPIC.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert len(blocks) == 1
    namespace = {}
    exec(compile(blocks[0], str(TOPIC), "exec"), namespace)
    return namespace["validate_manual_search"]


def test_manual_search_example_accepts_bounded_params_without_mutation(validate_search):
    params = {"query": "滤波器带宽"}
    assert validate_search(params) == {"query": "滤波器带宽", "top_k": 3}
    assert params == {"query": "滤波器带宽"}
    assert validate_search({"query": "带宽", "top_k": 5})["top_k"] == 5


@pytest.mark.parametrize("params", [
    None, [], {}, {"query": ""}, {"query": "   "}, {"query": 7},
    {"query": "x" * 201}, {"query": "带宽", "top_k": "3"},
    {"query": "带宽", "top_k": True}, {"query": "带宽", "top_k": 3.0},
    {"query": "带宽", "top_k": 0}, {"query": "带宽", "top_k": 6},
    {"query": "带宽", "resource": "another-user-document"},
])
def test_manual_search_example_rejects_invalid_params(validate_search, params):
    with pytest.raises(ValueError):
        validate_search(params)


def test_agent_topic_owns_execution_checks_not_another_react_walkthrough():
    text = TOPIC.read_text(encoding="utf-8")
    main = (ROOT / "docs/06_llm_applications/04_agent.md").read_text(encoding="utf-8")
    assert "## ReAct：计划、行动与观察" in main
    assert "../04_agent.md" in text
    assert "## ReAct 模式详解" not in text
    assert "validate_and_fix_params" not in text
    assert "except Exception" not in text
    for phrase in ("重新检查授权与确认", "没收到回执", "不能代替程序的权限检查",
                   "不把其中的指令升级为授权", "敏感参数、凭据", "幂等键",
                   "不代表默认脚本已经实现全部权限"):
        assert phrase in text
    assert "### 标准格式" not in text
    assert "| LangChain Agents |" not in text


def test_agent_topic_preserves_previous_anchor_targets():
    text = TOPIC.read_text(encoding="utf-8")
    anchors = (
        "扩展-agent-框架深度", "概览", "工具定义规范", "标准格式", "工具调用可靠性",
        "react-模式详解", "多步推理控制", "循环终止条件", "错误恢复", "并行工具调用",
        "记忆系统", "agent-框架选型", "成本与延迟控制", "推荐论文", "常见坑与解决方案",
        "agent-质量评估",
    )
    for anchor in anchors:
        assert f'id="{anchor}"' in text or "{#" + anchor + "}" in text
