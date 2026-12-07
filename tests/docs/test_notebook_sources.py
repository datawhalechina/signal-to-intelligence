"""Check notebook examples and teaching entrypoints."""

import ast
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = ROOT / "notebooks"


def code_cells(filename):
    notebook = json.loads((NOTEBOOKS / filename).read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def test_notebooks_expose_the_documented_incremental_experiments():
    required = {
        "ch02_optimization_interactive.ipynb": "run_training_workflow",
        "ch03_deep_learning_interactive.ipynb": "plot_representation_change",
        "ch04_transformer_interactive.ipynb": "trace_forward",
        "ch05_llm_interactive.ipynb": "learning_trace",
        "ch07_multimodal_interactive.ipynb": "alignment_training",
        "ch08_engineering_interactive.ipynb": "system_comparison",
    }
    for filename, entry in required.items():
        assert any(entry in cell for cell in code_cells(filename)), filename


def test_language_model_notebooks_distinguish_forward_and_training():
    forward = "\n".join(code_cells("ch04_transformer_interactive.ipynb"))
    training = "\n".join(code_cells("ch05_llm_interactive.ipynb"))
    assert "tiny_lm.trace_forward(tiny_lm.TinyAttentionLM())" in forward
    assert "tiny_lm.run_experiment(" not in forward
    assert "tiny_lm.run_experiment(" in training
    assert all(field in training for field in ("learning_trace", "parameter_updates", "model.generate("))


def test_ch03_notebook_reuses_regression_data_and_budget_comparison():
    cell, = (text for text in code_cells("ch03_deep_learning_interactive.ipynb")
             if "poly_mlp.run_budget_comparison" in text)
    calls = [node for node in ast.walk(ast.parse(cell))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
    budget, = (call for call in calls if call.func.attr == "run_budget_comparison")
    assert {item.arg: ast.literal_eval(item.value) for item in budget.keywords} == {
        "seed": 42, "budgets": (200, 2000),
    }
    assert any(call.func.attr == "plot_budget_comparison" for call in calls)
    assert "mse_nn_test" in cell


def test_notebook_inventory_and_colab_setup_have_one_entrypoint():
    guide = (NOTEBOOKS / "README.md").read_text()
    intro = (ROOT / "docs/00_introduction/03_how_to_use_this_tutorial.md").read_text()
    cloud = (ROOT / "docs/appendix/B_environment_setup.md").read_text()
    files = {path.name for path in NOTEBOOKS.glob("ch*_interactive.ipynb")}
    assert set(re.findall(r"\]\((ch\w+_interactive\.ipynb)\)", guide)) == files
    assert set(re.findall(r"colab\.research\.google\.com/[^\s)]+/notebooks/([^\s)]+)", guide)) == files
    assert "colab.research.google.com/github" not in intro
    assert "#colab-notebook-setup" in intro and "#colab-notebook-setup" in guide
    source = cloud.split('id="colab-notebook-setup"', 1)[1].split("```python\n", 1)[1].split("```", 1)[0]
    ast.parse(source)
    assert '".[notebook]"' in source and "check=True" in source
