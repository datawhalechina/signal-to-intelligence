"""Check that the chapter 3 probe really compares one held-out input."""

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
