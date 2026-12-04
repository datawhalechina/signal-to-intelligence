"""Catch syntax faults without requiring Jupyter or a running kernel."""

import ast
import json
from pathlib import Path


def test_notebook_code_cells_have_valid_python_syntax():
    root = Path(__file__).resolve().parents[1]
    for path in (root / "notebooks").glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            # These notebooks use only the matplotlib line magic.
            source = "".join(cell["source"])
            source = "\n".join("" if line.strip().startswith("%matplotlib ") else line
                               for line in source.splitlines())
            ast.parse(source, filename=f"{path.name}:cell{index}")


def test_notebooks_expose_the_documented_incremental_experiments():
    root = Path(__file__).resolve().parents[1] / "notebooks"
    required = {
        "ch02_optimization_interactive.ipynb": "run_training_workflow",
        "ch03_deep_learning_interactive.ipynb": "plot_representation_change",
        "ch04_transformer_interactive.ipynb": "trace_forward",
        "ch05_llm_interactive.ipynb": "learning_trace",
        "ch07_multimodal_interactive.ipynb": "alignment_training",
        "ch08_engineering_interactive.ipynb": "system_comparison",
    }
    for filename, entry in required.items():
        notebook = json.loads((root / filename).read_text(encoding="utf-8"))
        code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
        assert entry in code


def test_ch03_notebook_reuses_regression_data_and_budget_comparison():
    path = Path(__file__).resolve().parents[1] / "notebooks/ch03_deep_learning_interactive.ipynb"
    notebook = json.loads(path.read_text())
    sources = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "poly_mlp.run_budget_comparison(seed=42, budgets=(200, 2000))" in sources
    assert "poly_mlp.plot_budget_comparison" in sources
    assert "y = X ** 2" not in sources
    assert "不是同分布带噪测试风险" in sources
