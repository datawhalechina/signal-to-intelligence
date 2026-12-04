"""Guard fresh-checkout test preparation without requiring optional graph tools."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_make_prepares_assets_before_both_test_commands():
    for target in ("test", "test-cov"):
        result = subprocess.run(["make", "-n", target], cwd=ROOT, check=True,
                                capture_output=True, text=True)
        assert result.stdout.index("scripts/sync_assets.py") < result.stdout.index("python -m pytest")


def test_only_graph_cases_skip_when_networkx_is_unavailable():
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
    "tests/test_attention_topic_examples.py",
    "tests/test_ch04_transformer.py::TestTransformerDemos::test_graph_theory_demo_properties",
    "-q", "-o", "addopts="
]))
'''
    result = subprocess.run([sys.executable, "-c", program], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed, 3 skipped" in result.stdout
