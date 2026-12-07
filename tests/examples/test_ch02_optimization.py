"""Tests for Chapter 2: Optimization"""
import numpy as np


class TestLMSOptimizer:
    """Test LMS optimizer"""

    def test_lms_convergence(self, load_code_module):
        """Test that LMS converges"""
        optim = load_code_module("code/ch02_optimization/lms_vs_adam.py")
        X, y, _ = optim.generate_linear_data(n_samples=100, n_features=5, seed=42)
        _, losses = optim.train_lms(X, y, learning_rate=0.01, epochs=50)

        # Check convergence
        assert losses[-1] < losses[0]
        assert not np.any(np.isnan(losses))

    def test_lms_weight_estimation(self, load_code_module):
        """Test that LMS estimates weights correctly"""
        optim = load_code_module("code/ch02_optimization/lms_vs_adam.py")
        n_samples = 200
        w_true = np.array([1.0, -0.5, 2.0])
        X = np.random.randn(n_samples, len(w_true))
        y = X @ w_true
        w_lms, _ = optim.train_lms(X, y, learning_rate=0.01, epochs=100)

        # Check if estimated weights are close to true weights
        assert np.allclose(w_lms, w_true, atol=0.1)


class TestAdamOptimizer:
    """Test Adam optimizer"""

    def test_adam_convergence(self, load_code_module):
        """Test that Adam converges"""
        optim = load_code_module("code/ch02_optimization/lms_vs_adam.py")
        X, y, _ = optim.generate_linear_data(n_samples=100, n_features=5, seed=42)
        _, losses = optim.train_adam(X, y, learning_rate=0.01, epochs=50)

        # Check convergence
        assert losses[-1] < losses[0]
        assert not np.any(np.isnan(losses))

    def test_equal_budget_and_held_out_evaluation(self, load_code_module):
        """Compare a matched protocol without assuming a universal winner."""
        optim = load_code_module("code/ch02_optimization/lms_vs_adam.py")
        result = optim.run_experiment(n_samples=100, epochs=10)
        assert result["sample_visits_per_optimizer"] == result["updates"][-1] == 1000
        assert result["batch_size"] == 1
        for name in ["lms", "adam"]:
            assert result[f"losses_{name}"][-1] < result[f"losses_{name}"][0]
            expected = np.mean((result["X_test"] @ result[f"w_{name}"] - result["y_test"])**2)
            assert np.isclose(result[f"test_mse_{name}"], expected)
        assert not np.array_equal(result["X"], result["X_test"][:100])

    def test_adam_one_sample_step_uses_mse_gradient(self, load_code_module):
        optim = load_code_module("code/ch02_optimization/lms_vs_adam.py")
        x, y = np.array([[2.0]]), np.array([3.0])
        w, _ = optim.train_adam(x, y, learning_rate=0.1, epochs=1, epsilon=1.0)
        # grad = 2 * (0 - 3) * 2 = -12; bias-corrected m=-12, v=144.
        assert np.isclose(w[0], 1.2 / 13)


class TestSignalPatternMining:
    """Test the label-isolated synthetic data-mining experiment."""

    def test_feature_pipeline_is_finite_and_reproducible(self, load_code_module):
        mining = load_code_module("code/ch02_optimization/data_mining_patterns.py")
        first = mining.run_experiment(seed=17)
        second = mining.run_experiment(seed=17)

        assert first["data_kind"] == "synthetic_signal_windows"
        assert first["features"].shape == (108, 8)
        assert np.isfinite(first["features"]).all()
        assert np.allclose(first["features"], second["features"])
        assert np.array_equal(first["cluster_labels"], second["cluster_labels"])

    def test_hidden_labels_only_audit_unsupervised_outputs(self, load_code_module):
        mining = load_code_module("code/ch02_optimization/data_mining_patterns.py")
        result = mining.run_experiment(seed=42)
        metrics = result["metrics"]

        assert metrics["sample_count"] == 108
        assert metrics["feature_count"] == len(mining.FEATURE_NAMES)
        assert sum(metrics["pca_explained_variance_ratio"]) > 0.6
        assert 0.0 <= metrics["raw_feature_cluster_purity"] <= 1.0
        assert (
            metrics["raw_feature_cluster_purity"]
            > metrics["standardized_feature_cluster_purity"] + 0.2
        )
        expected_review_count = int(
            np.ceil(metrics["sample_count"] * metrics["anomaly_review_fraction"])
        )
        assert np.count_nonzero(result["flagged_anomalies"]) == expected_review_count
        assert 0.0 < metrics["anomaly_precision"] < 1.0
        assert 0.0 < metrics["anomaly_recall"] < 1.0
