"""Check that the chapter 3 probe really compares one held-out input."""

import json
import sys

import numpy as np


def test_representation_snapshots_and_parameter_changes(load_code_module, tmp_path):
    cnn = load_code_module("code/ch03_deep_learning_fast/mnist_cnn.py")
    result = cnn.run_experiment(train_samples=83, test_samples=20, epochs=3, num_filters=3)
    initial = cnn.SimpleCNN(num_filters=3, seed=42)
    expected = cnn.probe_representation(initial, result["X_test"][0])
    final = cnn.probe_representation(result["model"], result["X_test"][0])
    for name in expected:
        assert np.allclose(result["initial_probe"][name], expected[name])
        assert np.allclose(result["trained_probe"][name], final[name])
    for name, change in result["parameter_changes"].items():
        assert change > 0
        assert np.isclose(change, np.linalg.norm(getattr(result["model"], name) - getattr(initial, name)))
    assert not np.allclose(expected["feature_maps"], final["feature_maps"])
    assert np.isclose(final["probabilities"].sum(), 1)
    assert result["final_metrics"]["train"]["cross_entropy"] < result["initial_metrics"]["train"]["cross_entropy"]
    assert cnn.plot_representation_change(result, tmp_path / "probe.png").is_file()


def test_test_data_is_not_used_to_train_representation(load_code_module):
    cnn = load_code_module("code/ch03_deep_learning_fast/mnist_cnn.py")
    first = cnn.run_experiment(train_samples=33, test_samples=10, epochs=2, num_filters=2)
    second = cnn.run_experiment(train_samples=33, test_samples=20, epochs=2, num_filters=2)
    for name in first["parameter_changes"]:
        assert np.array_equal(getattr(first["model"], name), getattr(second["model"], name))


def test_cli_isolates_both_figures_and_reports_when_given_report_dir(
    load_code_module, tmp_path, monkeypatch
):
    cnn = load_code_module("code/ch03_deep_learning_fast/mnist_cnn.py")
    run_experiment = cnn.run_experiment

    def small_experiment(**kwargs):
        return run_experiment(train_samples=33, test_samples=10, **kwargs)

    monkeypatch.setattr(cnn, "run_experiment", small_experiment)
    monkeypatch.chdir(tmp_path)
    argv = ["mnist_cnn.py", "--epochs", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    cnn.main()

    figures = (cnn.OUTPUT_PATH, cnn.REPRESENTATION_PATH)
    default_files = figures + tuple(
        cnn.DEFAULT_REPORT_DIR / name for name in ("metrics.json", "probe.npz")
    )
    original = {path: path.read_bytes() for path in default_files}
    baseline_files = None
    for output_dir, rate in (("baseline", 0.01), ("slow", 0.001)):
        monkeypatch.setattr(
            sys, "argv", argv + ["--report-dir", output_dir, "--learning-rate", str(rate)]
        )
        cnn.main()
        run_dir = tmp_path / output_dir
        assert {file.name for file in run_dir.iterdir()} == {
            *(path.name for path in figures), "metrics.json", "probe.npz",
        }
        assert json.loads((run_dir / "metrics.json").read_text())["learning_rate"] == rate
        assert all((run_dir / path.name).read_bytes().startswith(b"\x89PNG") for path in figures)
        if output_dir == "baseline":
            baseline_files = {path: path.read_bytes() for path in run_dir.iterdir()}

    assert all(path.read_bytes() == data for path, data in original.items())
    assert all(path.read_bytes() == data for path, data in baseline_files.items())
    with np.load(tmp_path / "baseline/probe.npz") as baseline, np.load(
        tmp_path / "slow/probe.npz"
    ) as slow:
        np.testing.assert_array_equal(baseline["input"], slow["input"])
        assert not np.allclose(baseline["trained_probabilities"], slow["trained_probabilities"])
