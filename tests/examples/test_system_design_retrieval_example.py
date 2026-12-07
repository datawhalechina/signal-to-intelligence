"""Run the system-design lesson's fixed synthetic retrieval example."""

from pathlib import Path
import re


SYSTEM = Path(__file__).resolve().parents[2] / "docs/06_llm_applications/05_system_design.md"


def test_fixed_query_ranks_the_correct_image_under_each_representation(capsys):
    blocks = re.findall(r"```python\n(.*?)```", SYSTEM.read_text(encoding="utf-8"), re.DOTALL)
    block, = (snippet for snippet in blocks if "run_experiment" in snippet)
    scope = {}
    exec(compile(block, str(SYSTEM), "exec"), scope)
    assert scope["query"] == "a blue triangle on a dark background"
    assert scope["result"]["config"]["image_count"] == 18
    ranks = {}
    for line in capsys.readouterr().out.splitlines():
        baseline, *_, rank = line.split()
        ranks[baseline] = int(rank)
    assert ranks == {"coarse_without_shape": 3, "full_attributes": 1}
