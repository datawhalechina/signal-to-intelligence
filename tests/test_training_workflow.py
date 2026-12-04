"""Numerical and data-isolation checks for the chapter 2 training walkthrough."""

import json
from pathlib import Path

import numpy as np
import pytest


SCRIPT = "code/ch02_optimization/linear_logistic_regression.py"
ROOT = Path(__file__).resolve().parents[1]


def test_hand_calculation_and_gradient_check(load_code_module):
    model = load_code_module(SCRIPT)
    x, y, w = np.array([[1.0], [2.0]]), np.array([[3.0], [5.0]]), np.zeros((1, 1))
    loss, dw, db = model.linear_mse_and_gradients(x, y, w, 0.0)
    assert loss == 17.0
    assert dw[0, 0] == -13.0 and db == -8.0
    assert np.isclose(model.linear_mse_and_gradients(x, y, w - 0.1 * dw, -0.1 * db)[0], 1.685)
    h = 1e-6
    numerical_dw = (
        model.linear_mse_and_gradients(x, y, w + h, 0)[0]
        - model.linear_mse_and_gradients(x, y, w - h, 0)[0]
    ) / (2 * h)
    numerical_db = (
        model.linear_mse_and_gradients(x, y, w, h)[0]
        - model.linear_mse_and_gradients(x, y, w, -h)[0]
    ) / (2 * h)
    assert np.isclose(dw[0, 0], numerical_dw)
    assert np.isclose(db, numerical_db)


def test_splits_are_disjoint_complete_and_reproducible(load_code_module):
    model = load_code_module(SCRIPT)
    report = model.run_training_workflow()
    splits = [set(ids) for ids in report["split_indices"].values()]
    assert [len(ids) for ids in splits] == [144, 48, 48]
    assert set.union(*splits) == set(range(240))
    assert sum(map(len, splits)) == len(set.union(*splits))
    assert report == model.run_training_workflow()
    assert report["split_indices"] != model.run_training_workflow(seed=43)["split_indices"]


def test_recorded_steps_curves_and_validation_selection(load_code_module):
    model = load_code_module(SCRIPT)
    report = model.run_training_workflow()
    x, y = model.generate_linear_regression_data(n_samples=240)
    train, validation = (report["split_indices"][name] for name in ("train", "validation"))
    for candidate in report["candidates"]:
        first = candidate["first_step"]
        rate = candidate["learning_rate"]
        assert np.allclose(first["w_after"], -rate * np.asarray(first["dw"]))
        assert np.isclose(first["b_after"], -rate * first["db"])
        _, expected_dw, expected_db = model.linear_mse_and_gradients(
            x[train], y[train], np.zeros((1, 1)), 0
        )
        assert np.allclose(first["dw"], expected_dw.ravel())
        assert first["db"] == expected_db
        example = first["example"]
        assert example["sample_index"] == train[0]
        assert np.isclose(
            example["prediction_after"], np.dot(example["x"], first["w_after"]) + first["b_after"]
        )
        for name in ("train", "validation"):
            assert len(candidate[f"{name}_curve"]) == report["steps"] + 1
            assert candidate[f"{name}_mse"] == candidate[f"{name}_curve"][-1]
        for name, ids in (("train", train), ("validation", validation)):
            expected = np.mean(
                (x[ids] @ np.asarray(candidate["w"]).reshape(-1, 1) + candidate["b"] - y[ids]) ** 2
            )
            assert np.isclose(candidate[f"{name}_mse"], expected)
    assert report["selected_index"] == int(
        np.argmin([c["validation_mse"] for c in report["candidates"]])
    )
    assert np.isclose(
        report["test_mse"],
        np.mean((np.asarray(report["test_predictions"]) - report["test_targets"]) ** 2),
    )


def test_test_targets_do_not_affect_training_or_selection(load_code_module):
    model = load_code_module(SCRIPT)
    original = model.run_training_workflow()
    x, y = model.generate_linear_regression_data(n_samples=240)
    y[original["split_indices"]["test"]] += 100
    perturbed = model.run_training_workflow(data=(x, y))
    assert original["candidates"] == perturbed["candidates"]
    assert original["selected_index"] == perturbed["selected_index"]
    assert original["test_predictions"] == perturbed["test_predictions"]
    assert perturbed["test_mse"] > original["test_mse"] + 1000


def test_validation_targets_do_not_enter_parameter_updates(load_code_module):
    model = load_code_module(SCRIPT)
    original = model.run_training_workflow()
    x, y = model.generate_linear_regression_data(n_samples=240)
    y[original["split_indices"]["validation"]] += 20
    perturbed = model.run_training_workflow(data=(x, y))
    for first, second in zip(original["candidates"], perturbed["candidates"]):
        for key in ("w", "b", "train_curve", "first_step"):
            assert first[key] == second[key]
        assert first["validation_mse"] != second["validation_mse"]


def test_report_is_json_serializable_and_figure_can_be_saved(load_code_module, tmp_path):
    model = load_code_module(SCRIPT)
    report = model.run_training_workflow()
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    output = model.plot_training_workflow(report, tmp_path / "workflow.png")
    assert output.is_file() and output.stat().st_size > 1000


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": 0},
        {"learning_rates": []},
        {"learning_rates": [float("nan")]},
        {"learning_rates": [-0.1]},
    ],
)
def test_invalid_training_configuration_is_rejected(load_code_module, kwargs):
    with pytest.raises(ValueError):
        load_code_module(SCRIPT).run_training_workflow(**kwargs)


def test_walkthrough_has_matching_practice_code_and_diagrams():
    section = (ROOT / "docs/02_optimization/01_gradient_descent.md").read_text()
    readme = (ROOT / "docs/02_optimization/README.md").read_text()
    assert "linear_logistic_regression.py --workflow" in section and "--workflow" in readme
    assert "ch02-training-workflow.svg" in section
    assert "ch02_training_workflow.png" in section
    assert "mmse_vs_nn.py" not in section
    assert "--workflow" in (ROOT / "Makefile").read_text()
