"""Run the request-allocation example and check costs and capacity."""

from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[2] / "docs"
BASIC = ROOT / "02_optimization/extensions/operations_research_basics.md"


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
