"""Check loss gradients, plot semantics and executable Chapter 2 tasks."""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
REGRESSION = "code/ch02_optimization/linear_logistic_regression.py"
TREE = "code/ch02_optimization/decision_tree_random_forest.py"


def test_logistic_loss_matches_finite_difference(load_code_module):
    model = load_code_module(REGRESSION)
    x = np.array([[1., .2], [-.5, 2.], [3., -1.]])
    y = np.array([[1.], [0.], [1.]])
    w, b = np.array([[.3], [-.4]]), .1
    loss, dw, db = model.logistic_loss_and_gradients(x, y, w, b)
    step = 1e-6
    expected = np.zeros_like(w)
    for i in range(len(w)):
        direction = np.zeros_like(w)
        direction[i] = step
        expected[i] = (model.logistic_loss_and_gradients(x, y, w + direction, b)[0]
                       - model.logistic_loss_and_gradients(x, y, w - direction, b)[0]) / (2 * step)
    expected_b = (model.logistic_loss_and_gradients(x, y, w, b + step)[0]
                  - model.logistic_loss_and_gradients(x, y, w, b - step)[0]) / (2 * step)
    np.testing.assert_allclose(dw, expected, atol=1e-9)
    np.testing.assert_allclose(db, expected_b, atol=1e-9)
    p = model.sigmoid(x @ w + b)
    assert np.isclose(loss, -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def test_extreme_logits_keep_confident_errors_visible(load_code_module):
    model = load_code_module(REGRESSION)
    x, w = np.array([[-1000.], [1000.]]), np.ones((1, 1))
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        probabilities = model.sigmoid(x)
        bad_loss, dw, db = model.logistic_loss_and_gradients(x, np.array([[1.], [0.]]), w, 0.)
        good_loss, _, _ = model.logistic_loss_and_gradients(x, np.array([[0.], [1.]]), w, 0.)
    np.testing.assert_array_equal(probabilities, [[0.], [1.]])
    assert bad_loss == 1000. and good_loss == 0.
    np.testing.assert_allclose(dw, [[1000.]])
    assert db == 0.


def test_binary_label_dtype_and_shape_do_not_change_loss_or_accuracy(load_code_module):
    model = load_code_module(REGRESSION)
    x, w = np.array([[1.], [-1.]]), np.array([[2.]])
    reference = model.logistic_loss_and_gradients(x, np.array([[1.], [0.]]), w, 0.)
    for dtype in (np.uint8, np.int64, bool, float):
        for shape in ((2,), (2, 1)):
            y = np.array([1, 0], dtype=dtype).reshape(shape)
            actual = model.logistic_loss_and_gradients(x, y, w, 0.)
            assert actual[0] == reference[0]
            np.testing.assert_array_equal(actual[1], reference[1])
            assert actual[2] == reference[2]
            assert model.classification_accuracy(x, y, w, 0.) == 1.
            fitted = model.train_logistic_regression(x, y, epochs=1)
            baseline = model.train_logistic_regression(x, y.astype(float).reshape(-1, 1), epochs=1)
            np.testing.assert_array_equal(fitted[0], baseline[0])
            assert fitted[1:] == baseline[1:]


def test_binary_batch_rejects_invalid_labels_and_shapes(load_code_module):
    model = load_code_module(REGRESSION)
    x, w = np.ones((2, 1)), np.ones((1, 1))
    for y in (np.array([0., 2.]), np.array([0., np.nan]), np.array([[0., 1.]]),
              np.array([0.]), np.array([0., .5])):
        with pytest.raises(ValueError, match="binary"):
            model.logistic_loss_and_gradients(x, y, w, 0.)
        with pytest.raises(ValueError, match="binary"):
            model.classification_accuracy(x, y, w, 0.)
        with pytest.raises(ValueError, match="binary"):
            model.train_logistic_regression(x, y, epochs=1)
    with pytest.raises(ValueError, match="nonempty"):
        model.logistic_loss_and_gradients(np.empty((0, 1)), [], w, 0.)
    for bad_w, bad_b in ((w.ravel(), 0.), (w, np.array([0.])), (w * np.nan, 0.)):
        with pytest.raises(ValueError):
            model.logistic_loss_and_gradients(x, [0, 1], bad_w, bad_b)


def test_summary_scores_the_returned_parameters(load_code_module, capsys):
    model = load_code_module(REGRESSION)
    result = model.run_experiment()
    model.print_summary(result)
    output = capsys.readouterr().out
    expected_mse = model.linear_mse_and_gradients(
        result['X_lr'], result['y_lr'], result['w_lr'], result['b_lr'])[0]
    expected_bce = model.logistic_loss_and_gradients(
        result['X_logistic'], result['y_logistic'], result['w_logistic'], result['b_logistic'])[0]
    assert f"更新后损失: {expected_mse:.6f}" in output
    assert f"更新后损失: {expected_bce:.6f}" in output
    assert not np.isclose(expected_mse, result['losses_lr'][-1])
    assert not np.isclose(expected_bce, result['losses_logistic'][-1])


def test_logistic_single_update_uses_reported_gradient(load_code_module):
    model = load_code_module(REGRESSION)
    x, y = model.generate_logistic_regression_data(seed=17)
    initial = np.random.RandomState(20).randn(2, 1) * .1
    loss, dw, db = model.logistic_loss_and_gradients(x, y, initial, 0.)
    w, b, losses = model.train_logistic_regression(x, y, seed=17, epochs=1)
    np.testing.assert_allclose(w, initial - .01 * dw)
    assert b == -.01 * db and losses == [loss]


def test_default_cli_honors_seed(load_code_module, monkeypatch):
    model = load_code_module(REGRESSION)
    seeds = []
    monkeypatch.setattr(sys, "argv", ["regression.py", "--seed", "17"])
    monkeypatch.setattr(model, "run_experiment", lambda seed: seeds.append(seed) or {})
    monkeypatch.setattr(model, "print_summary", lambda result: None)
    monkeypatch.setattr(model, "plot_results", lambda result: "not-written.png")
    model.main()
    assert seeds == [17]


def test_classification_background_and_labels_use_same_colors(load_code_module, monkeypatch, tmp_path):
    model = load_code_module(REGRESSION)
    maps = []
    from matplotlib.axes import Axes
    original = Axes.contourf

    def capture(axis, *args, **kwargs):
        surface = original(axis, *args, **kwargs)
        maps.append(surface.cmap)
        return surface

    monkeypatch.setattr(Axes, "contourf", capture)
    model.plot_results(model.run_experiment(), tmp_path / "regression.png")
    assert len(maps) == 1
    low, high = maps[0](0.), maps[0](1.)
    assert low[2] > low[0] and high[0] > high[2]  # blue class 0, red class 1


def execute_task(relative_path, marker, monkeypatch):
    monkeypatch.chdir(ROOT)
    path = ROOT / "docs/02_optimization" / relative_path
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(), re.DOTALL)
    source = next(block for block in blocks if marker in block)
    scope = {}
    exec(compile(source, str(path), "exec"), scope)
    return scope


def test_regression_task_records_final_not_preupdate_loss(monkeypatch):
    scope = execute_task("05_linear_logistic_regression.md", "logistic_rows =", monkeypatch)
    rows, module = scope["logistic_rows"], scope["regression_demo"]
    assert [row["updates"] for row in rows] == [20, 200]
    assert rows[1]["train_loss"] < rows[0]["train_loss"]
    for row in rows:
        w, b, _ = module.train_logistic_regression(scope["x"], scope["y"], epochs=row["updates"], seed=42)
        assert row["train_loss"] == module.logistic_loss_and_gradients(scope["x"], scope["y"], w, b)[0]


def test_tree_task_selects_validation_only(monkeypatch):
    scope = execute_task("07_decision_trees_random_forest.md", "depth_candidates,", monkeypatch)
    rows = scope["depth_candidates"]
    assert [row["depth"] for row in rows] == [3, 12]
    assert all("test_accuracy" not in row for row in rows)
    selected = max(range(len(rows)), key=lambda i: rows[i]["validation_accuracy"])
    assert selected == scope["selected_depth_index"]
    model = scope["depth_models"][selected]
    assert scope["selected_test_accuracy"] == np.mean((model.predict(scope["test_x"]) > .5) == scope["test_y"])


def test_forest_averages_probabilities_not_hard_votes(load_code_module):
    module = load_code_module(TREE)
    forest = module.SimpleRandomForest()
    values = (.49, .49, 1.)
    forest.trees = [SimpleNamespace(predict=lambda x, p=p: np.full(len(x), p)) for p in values]
    prediction = forest.predict(np.zeros((1, 2)))
    np.testing.assert_allclose(prediction, [.66])
    assert prediction[0] > .5 and np.mean(np.array(values) > .5) < .5
