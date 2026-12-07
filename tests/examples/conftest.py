"""Shared runner for fenced Python examples used by the tutorial tests."""
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def run_doc_example(monkeypatch):
    monkeypatch.chdir(ROOT)

    def run(relative_path, marker):
        source = ROOT / "docs" / relative_path
        text = source.read_text(encoding="utf-8")
        blocks = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
        matching = [block for block in blocks if marker in block]
        assert len(matching) == 1, (source, marker, len(matching))
        scope = {}
        exec(compile(matching[0], str(source), "exec"), scope)
        return scope

    return run
