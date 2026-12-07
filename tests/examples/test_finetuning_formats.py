"""Execute the documented converter without loading models or datasets."""

from copy import deepcopy
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[2]
TOPIC = ROOT / "docs/06_llm_applications/extensions/finetuning_advanced.md"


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
