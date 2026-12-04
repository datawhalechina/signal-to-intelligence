"""Execute the documented converter without loading models or datasets."""

from copy import deepcopy
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
TOPIC = ROOT / "docs/06_llm_applications/extensions/finetuning_advanced.md"
METHODS = ROOT / "docs/05_llm_basics/extensions/finetuning_survey.md"


@pytest.fixture
def convert():
    blocks = re.findall(r"```python\n(.*?)```", TOPIC.read_text(), re.DOTALL)
    assert len(blocks) == 1
    namespace = {}
    exec(compile(blocks[0], str(TOPIC), "exec"), namespace)
    return namespace["training_messages"]


@pytest.mark.parametrize("context", [None, "", "   ", "设备温度超限"])
def test_alpaca_conversion_preserves_input(convert, context):
    record = {"instruction": "提取类型", "output": "温度告警"}
    if context is not None:
        record["input"] = context
    before = deepcopy(record)
    messages = convert(record, "alpaca")
    expected = "提取类型" + ("\n" + context if context and context.strip() else "")
    assert messages == [{"role": "user", "content": expected},
                        {"role": "assistant", "content": "温度告警"}]
    assert record == before


def test_sharegpt_multiple_rounds_preserve_order_and_input(convert):
    record = {"conversations": [
        {"from": "human", "value": "问题一"}, {"from": "gpt", "value": "回答一"},
        {"from": "human", "value": "问题二"}, {"from": "gpt", "value": "回答二"},
    ]}
    before = deepcopy(record)
    result = convert(record, "sharegpt")
    assert [item["role"] for item in result] == ["user", "assistant"] * 2
    assert [item["content"] for item in result] == ["问题一", "回答一", "问题二", "回答二"]
    result[0]["content"] = "changed"
    assert record == before


@pytest.mark.parametrize("record,format_name", [
    (None, "alpaca"), ([], "alpaca"), ({}, "unknown"), ({}, "alpaca"),
    ({"instruction": "x"}, "alpaca"),
    ({"instruction": " ", "output": "y"}, "alpaca"),
    ({"instruction": 1, "output": "y"}, "alpaca"),
    ({"instruction": "x", "output": " "}, "alpaca"),
    ({"instruction": "x", "output": 1}, "alpaca"),
    ({"instruction": "x", "output": "y", "input": None}, "alpaca"),
    ({"instruction": "x", "output": "y", "system": "z"}, "alpaca"),
    ({}, "sharegpt"), ({"conversations": None}, "sharegpt"),
    ({"conversations": []}, "sharegpt"),
    ({"conversations": [{"from": "human", "value": "x"}]}, "sharegpt"),
    ({"conversations": [], "system": "x"}, "sharegpt"),
])
def test_rejects_invalid_records(convert, record, format_name):
    with pytest.raises(ValueError):
        convert(record, format_name)


@pytest.mark.parametrize("bad_turn", [
    None, {"from": "human", "value": "wrong order"},
    {"from": "system", "value": "unsupported"},
    {"from": "tool", "value": "unsupported"},
    {"from": "gpt", "value": " "}, {"from": "gpt", "value": 1},
    {"from": "gpt"}, {"from": "gpt", "value": "y", "image": "x"},
])
def test_rejects_invalid_sharegpt_turns(convert, bad_turn):
    record = {"conversations": [{"from": "human", "value": "x"}, bad_turn]}
    with pytest.raises(ValueError):
        convert(record, "sharegpt")


def test_method_and_workflow_topics_have_distinct_responsibilities():
    methods, engineering = METHODS.read_text(), TOPIC.read_text()
    assert "../04_finetuning.md#" in methods
    assert "../../06_llm_applications/extensions/finetuning_advanced.md" in methods
    assert "../../05_llm_basics/extensions/finetuning_survey.md" in engineering
    assert "def training_messages" not in methods
    for stale in ("3,407,872", "base_model.generate(prompt)", "finetuned_model.generate(prompt)"):
        assert stale not in engineering
    for phrase in ("同一基础模型修订", "最终测试结果和重载检查", "格式转换检查",
                   "可独立运行文本数据转换示例", "有效 token", "来源组"):
        assert phrase in engineering
    assert "日志 LoRA 实验" in engineering
    assert "转换检查、真实更新、重载一致性与任务收益" in engineering


def test_workflow_preserves_previous_anchor_targets():
    text = TOPIC.read_text()
    for anchor in (
        "扩展-微调工程实践", "概览", "数据准备", "数据格式", "数据质量检查",
        "数据增强", "数据规模实验", "主流微调工具", "peft-hugging-face",
        "llama-factory", "unsloth", "工具选型建议", "训练配置参考", "关键超参数",
        "训练监控", "评估与合并", "评估微调效果", "合并-lora-权重",
        "常见坑与避坑指南", "后续步骤",
    ):
        assert f'id="{anchor}"' in text or "{#" + anchor + "}" in text
