"""The non-graph attention examples run even when NetworkX is absent."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def test_only_graph_cases_skip_when_networkx_is_unavailable():
    nodes = [
        "tests/examples/test_attention_topic_examples.py",
        "tests/examples/test_transformer_demos.py::TestTransformerDemos::test_graph_theory_demo_properties",
    ]
    program = '''
import importlib.abc
import sys
class NoNetworkx(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "networkx" or fullname.startswith("networkx."):
            raise ModuleNotFoundError("No module named 'networkx'", name="networkx")
sys.meta_path.insert(0, NoNetworkx())
import pytest
raise SystemExit(pytest.main([
    *sys.argv[1:],
    "-q", "-o", "addopts="
]))
'''
    result = subprocess.run([sys.executable, "-c", program, *nodes], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed, 3 skipped" in result.stdout
