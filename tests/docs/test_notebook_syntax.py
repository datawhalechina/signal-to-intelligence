"""Catch notebook syntax faults without Jupyter or a running kernel."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_notebook_code_cells_have_valid_python_syntax():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert notebooks, "No notebooks found under notebooks/"
    for path in notebooks:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            # The tutorial uses the matplotlib line magic.
            source = "".join(cell["source"])
            source = "\n".join("" if line.strip().startswith("%matplotlib ") else line
                               for line in source.splitlines())
            ast.parse(source, filename=f"{path.name}:cell{index}")
