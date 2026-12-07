"""Execute the bounded documentation example; do not invoke external tools."""

from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[2]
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
