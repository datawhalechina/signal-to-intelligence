"""Run the topic examples and verify source-to-receiver graph directions."""
from pathlib import Path
import re

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def run_topic(name, *, reverse_edge=False):
    path = ROOT / "docs/04_transformer/extensions" / name
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(), re.DOTALL)
    assert len(blocks) == 1
    code = blocks[0]
    if reverse_edge:
        assert "receiver, source = 2, 0" in code
        code = code.replace("receiver, source = 2, 0", "receiver, source = 0, 2")
    scope = {}
    exec(compile(code, str(path), "exec"), scope)
    return scope


def test_mask_removes_only_the_selected_source_to_receiver_edge():
    s = run_topic("graph_theory_basics.md")
    np.testing.assert_allclose(s["blocked_weights"].sum(axis=1), 1)
    np.testing.assert_allclose(s["blocked_weights"][:2], s["weights"][:2])
    assert s["blocked_weights"][2, 0] == 0
    assert s["blocked_weights"][0, 2] > 0
    np.testing.assert_allclose(s["changed"][:2] - s["blocked"][:2],
                               10 * s["blocked_weights"][:2, :1])
    np.testing.assert_allclose(s["changed"][2], s["blocked"][2])
    # Swapping source and receiver must change the opposite row.
    s = run_topic("graph_theory_basics.md", reverse_edge=True)
    assert s["blocked_weights"][0, 2] == 0
    assert s["blocked_weights"][2, 0] > 0
    np.testing.assert_allclose(s["weights"][1:], s["blocked_weights"][1:])
    np.testing.assert_allclose(s["blocked"][0], s["changed"][0])


def test_query_scale_and_value_changes_have_distinct_effects():
    s = run_topic("vector_space_basics.md")
    np.testing.assert_allclose(s["dot"], [6, 4])
    np.testing.assert_allclose(s["cosine"], [6 / np.sqrt(40), 1 / np.sqrt(2)])
    assert s["scaled_weights"][0, 0] > s["weights"][0, 0]
    np.testing.assert_allclose(s["value_weights"], s["weights"])
    np.testing.assert_allclose(s["value_output"] - s["output"], 3*s["weights"][:, :1])


@pytest.mark.parametrize("seed", [0, 42])
def test_plot_graph_edges_follow_value_message_direction(load_code_module, seed):
    pytest.importorskip("networkx", reason="Optional graph demo requires networkx")
    module = load_code_module("code/ch04_transformer/graph_theory_demo.py")
    result = module.run_experiment(seed=seed)
    weights, graph = result["attention_weights"], result["attention_graph"]
    for receiver in range(len(weights)):
        for source in range(len(weights)):
            assert graph.has_edge(source, receiver) == (weights[receiver, source] > 0.1)
            if graph.has_edge(source, receiver):
                assert graph[source][receiver]["weight"] == weights[receiver, source]
