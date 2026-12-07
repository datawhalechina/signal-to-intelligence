"""Tests for Chapter 3: Deep Learning"""
import numpy as np


class TestPolynomialVsMLP:
    """Test polynomial fitting vs MLP"""

    def test_mlp_backward_matches_mean_squared_error(self, load_code_module):
        poly = load_code_module("code/ch03_deep_learning_fast/polynomial_vs_mlp.py")
        model = poly.SimpleNN(1, 2, 2, learning_rate=0.01, seed=4)
        model.b1[:] = 0.5  # Keep away from ReLU's nondifferentiable point.
        x = np.array([[0.2], [0.7]])
        y = np.array([[0.1, 0.4], [0.5, 0.2]])
        numerical = {}
        for name in ["W1", "b1", "W2", "b2"]:
            parameter = getattr(model, name)
            gradient = np.zeros_like(parameter)
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + 1e-6
                plus = np.mean((model.forward(x) - y)**2)
                parameter[index] = original - 1e-6
                minus = np.mean((model.forward(x) - y)**2)
                parameter[index] = original
                gradient[index] = (plus - minus) / 2e-6
            numerical[name] = gradient
        before = {name: getattr(model, name).copy() for name in numerical}
        model.backward(x, y, model.forward(x))
        for name in numerical:
            assert np.allclose((before[name] - getattr(model, name)) / model.lr, numerical[name], atol=1e-7)

    def test_mlp_output_shape(self, load_code_module):
        """Test MLP output shape"""
        poly = load_code_module("code/ch03_deep_learning_fast/polynomial_vs_mlp.py")
        n_samples = 100
        input_size = 1
        hidden_size = 16
        output_size = 1

        X = np.random.randn(n_samples, input_size)
        model = poly.SimpleNN(input_size, hidden_size, output_size, seed=42)
        output = model.forward(X)

        assert output.shape == (n_samples, output_size)

    def test_mlp_training_reduces_loss_without_claiming_function_fit(self, load_code_module):
        """Loss decrease alone is not evidence that a nonlinear function was learned."""
        poly = load_code_module("code/ch03_deep_learning_fast/polynomial_vs_mlp.py")
        n_samples = 200
        X = np.linspace(-1, 1, n_samples).reshape(-1, 1)
        y = X ** 2  # Nonlinear function

        model = poly.SimpleNN(
            input_dim=1,
            hidden_dim=16,
            output_dim=1,
            learning_rate=0.01,
            seed=42,
        )
        losses = model.train(X, y, epochs=100)

        assert losses[-1] < losses[0]
        assert np.isfinite(losses).all()

    def test_budget_comparison_controls_data_and_initialization(self, load_code_module):
        poly = load_code_module("code/ch03_deep_learning_fast/polynomial_vs_mlp.py")
        result = poly.run_budget_comparison(budgets=(200, 2000))
        short, long = result["runs"].values()
        for key in ("x_train", "y_train", "x_test", "y_test"):
            np.testing.assert_array_equal(short[key], long[key])
        np.testing.assert_array_equal(short["nn_losses"], long["nn_losses"][:200])
        constant = short["y_train"].mean()
        assert result["constant_prediction"] == constant
        assert result["baseline_reference_mse"] == np.mean((short["y_test"] - constant)**2)
        for run in result["runs"].values():
            prediction = run["nn"].forward(run["x_test"][:, None])[:, 0]
            assert run["mse_nn_test"] == np.mean((prediction - run["y_test"])**2)
        for budgets in ((), (0,), (200, 200), (2.5,)):
            with np.testing.assert_raises(ValueError):
                poly.run_budget_comparison(budgets=budgets)


class TestCNNStructure:
    """Test CNN structure"""

    def test_cnn_convolution_and_head_gradients(self, load_code_module):
        cnn = load_code_module("code/ch03_deep_learning_fast/mnist_cnn.py")
        model = cnn.SimpleCNN(num_filters=2, seed=3)
        x, y = cnn.generate_pattern_data(3, seed=5)
        _, gradients = model.loss_and_gradients(x, y)
        for name, index in [("conv1_filters", (0, 1, 1)), ("fc_weights", (10, 0)), ("fc_bias", (0, 0))]:
            parameter = getattr(model, name)
            original = parameter[index]
            parameter[index] = original + 1e-6
            plus, _ = model.loss_and_gradients(x, y)
            parameter[index] = original - 1e-6
            minus, _ = model.loss_and_gradients(x, y)
            parameter[index] = original
            assert np.isclose(gradients[name][index], (plus - minus) / 2e-6, atol=1e-6)

    def test_cnn_actually_trains_and_handles_partial_batches(self, load_code_module):
        cnn = load_code_module("code/ch03_deep_learning_fast/mnist_cnn.py")
        result = cnn.run_experiment(train_samples=203, test_samples=50, epochs=8, num_filters=4)
        initial = cnn.SimpleCNN(num_filters=4, seed=42)
        assert not np.allclose(initial.conv1_filters, result["model"].conv1_filters)
        assert not np.allclose(initial.fc_weights, result["model"].fc_weights)
        assert result["losses"][-1] < result["losses"][0]
        assert result["test_acc"] > 0.6
        assert not np.array_equal(result["X_train"][:50], result["X_test"])
        # A batch larger than the dataset must still perform one update.
        model, losses = cnn.train_cnn(result["X_train"][:3], result["y_train"][:3], batch_size=32, epochs=1)
        assert np.isfinite(losses).all()

    def test_cnn_output_shape(self, load_code_module):
        cnn = load_code_module("code/ch03_deep_learning_fast/mnist_cnn.py")
        model = cnn.SimpleCNN(num_filters=16, kernel_size=3, seed=42)
        X = np.random.randn(8, 28, 28)
        output = model.forward(X)

        assert output.shape == (8, 10)

    def test_cnn_run_experiment(self, load_code_module):
        cnn = load_code_module("code/ch03_deep_learning_fast/mnist_cnn.py")
        result = cnn.run_experiment(
            seed=42,
            train_samples=64,
            test_samples=16,
            epochs=2,
            batch_size=16,
        )

        assert result["X_train"].shape == (64, 28, 28)
        assert result["X_test"].shape == (16, 28, 28)
        assert len(result["losses"]) == result["epochs"]
        assert np.isfinite(result["train_acc"])
        assert np.isfinite(result["test_acc"])


class TestRNNStructure:
    """Test RNN structure"""

    def test_rnn_hidden_state_shape(self, load_code_module):
        """Test RNN hidden state shape"""
        rnn = load_code_module("code/ch03_deep_learning_fast/rnn_structure.py")
        seq_length = 50
        input_size = 3
        hidden_size = 8

        X = np.random.randn(seq_length, input_size)
        weights = rnn.initialize_rnn_weights(input_size, hidden_size, seed=42)
        _, h_states = rnn.run_rnn_forward(X, weights)

        assert h_states.shape == (seq_length, hidden_size)

    def test_rnn_hidden_state_evolution(self, load_code_module):
        """Test that RNN hidden states evolve over time"""
        rnn = load_code_module("code/ch03_deep_learning_fast/rnn_structure.py")
        seq_length = 50
        input_size = 3
        hidden_size = 8

        X = np.random.randn(seq_length, input_size)
        weights = rnn.initialize_rnn_weights(input_size, hidden_size, seed=42)
        _, h_states = rnn.run_rnn_forward(X, weights)

        # Check that hidden states are not all the same
        assert not np.allclose(h_states[0], h_states[-1])

    def test_rnn_bounded_activation(self, load_code_module):
        """Test that RNN activations are bounded"""
        rnn = load_code_module("code/ch03_deep_learning_fast/rnn_structure.py")
        seq_length = 50
        input_size = 3
        hidden_size = 8

        X = np.random.randn(seq_length, input_size)
        weights = rnn.initialize_rnn_weights(input_size, hidden_size, seed=42)
        _, h_states = rnn.run_rnn_forward(X, weights)

        # tanh output should be in [-1, 1]
        assert np.all(h_states >= -1.0)
        assert np.all(h_states <= 1.0)


class TestSequenceModels1DSignal:
    """Test sequence models on 1D signals"""

    def test_sequence_model_shapes_and_values(self, load_code_module):
        sequence_models = load_code_module(
            "code/ch03_deep_learning_fast/sequence_models_1d_signal.py"
        )
        result = sequence_models.run_experiment(seed=42)

        assert result["timesteps"] == 200
        assert result["signal"].shape == (200,)
        assert result["cnn_edge"].shape == (200,)
        assert result["cnn_smooth"].shape == (200,)
        assert result["rnn_state"].shape == (200,)
        assert result["distance_summary"].shape == (200,)
        assert result["attention_output"].shape == (200,)
        assert np.isfinite(result["global_context"])
        assert np.isfinite(result["signal"]).all()
        assert np.isfinite(result["cnn_edge"]).all()
        assert np.isfinite(result["cnn_smooth"]).all()
        assert np.isfinite(result["rnn_state"]).all()
        assert np.isfinite(result["distance_summary"]).all()
        assert np.isfinite(result["attention_output"]).all()

    def test_attention_depends_on_content_and_causal_output_hides_future(self, load_code_module):
        demo = load_code_module("code/ch03_deep_learning_fast/sequence_models_1d_signal.py")
        signal = np.array([0.2, 0.5, -0.1, 0.8, -0.3])
        output, weights = demo.content_attention(signal, causal=True)
        changed = signal.copy()
        changed[3:] += 4
        other, other_weights = demo.content_attention(changed, causal=True)
        assert np.allclose(weights.sum(axis=1), 1)
        assert np.allclose(np.triu(weights, 1), 0)
        assert np.allclose(output[:3], other[:3])
        assert not np.allclose(weights[3:], other_weights[3:])
