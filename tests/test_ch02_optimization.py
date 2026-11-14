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

    def test_adam_vs_lms(self, load_code_module):
        """Test that Adam converges faster than LMS"""
        optim = load_code_module("code/ch02_optimization/lms_vs_adam.py")
        X, y, _ = optim.generate_linear_data(n_samples=100, n_features=5, seed=42)
        _, losses_lms = optim.train_lms(X, y, learning_rate=0.01, epochs=50)
        _, losses_adam = optim.train_adam(X, y, learning_rate=0.1, epochs=100)

        # Adam should converge to lower loss than LMS (100 epochs vs 50 epochs)
        assert losses_adam[-1] <= losses_lms[-1]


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
