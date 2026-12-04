"""Check estimators against their likelihoods, not only finite outputs."""

import numpy as np
import pytest


def test_amplitude_posterior_matches_gaussian_completion(load_code_module):
    module = load_code_module("code/ch01_dsp/parameter_estimation.py")
    h = np.array([1., -2., 0.5])
    y = np.array([2., -3., 0.2])
    result = module.estimate_amplitude(y, h, 0.4, prior_mean=-1., prior_variance=0.7)
    expected_variance = 1 / (np.dot(h, h) / 0.4 + 1 / 0.7)
    expected_mean = expected_variance * (np.dot(h, y) / 0.4 - 1 / 0.7)
    assert result["ls"] == pytest.approx(np.linalg.lstsq(h[:, None], y, rcond=None)[0][0])
    assert result["mle"] == result["ls"]
    assert result["posterior_mean"] == pytest.approx(expected_mean)
    assert result["posterior_variance"] == pytest.approx(expected_variance)
    # The posterior precision must include every observation's template energy.
    repeated = module.estimate_amplitude(np.tile(y, 2), np.tile(h, 2), 0.4, -1., 0.7)
    assert repeated["posterior_variance"] < result["posterior_variance"]


def test_amplitude_monte_carlo_matches_theory(load_code_module):
    module = load_code_module("code/ch01_dsp/parameter_estimation.py")
    result = module.run_experiment(n_trials=20000, n_samples=50)
    assert result["prior_mean"] != result["true_amplitude"]
    assert abs(result["ls_statistics"]["bias"]) < 0.003
    assert result["ls_statistics"]["variance"] == pytest.approx(result["crb"], rel=0.04)
    assert result["bayes_statistics"]["variance"] == pytest.approx(result["bayes_theory_variance"], rel=0.04)
    assert result["bayes_statistics"]["bias"] == pytest.approx(result["bayes_theory_bias"], abs=0.003)
    for key in ("ls_statistics", "bayes_statistics"):
        stats = result[key]
        assert stats["mse"] == pytest.approx(stats["variance"] + stats["bias"]**2)
    assert not np.isclose(result["posterior_variance"], result["bayes_theory_variance"])


def test_amplitude_precision_scales_with_data_and_noise(load_code_module):
    module = load_code_module("code/ch01_dsp/parameter_estimation.py")
    base = module.run_experiment(n_samples=100, n_trials=10)
    longer = module.run_experiment(n_samples=200, n_trials=10)
    noisier = module.run_experiment(noise_variance=0.4, n_trials=10)
    assert longer["crb"] == pytest.approx(base["crb"] / 2)
    assert noisier["crb"] == pytest.approx(base["crb"] * 2)
    for kwargs in ({"noise_variance": 0}, {"n_trials": 1}, {"n_samples": 0}):
        with pytest.raises(ValueError):
            module.run_experiment(**kwargs)


def test_mmse_uses_population_parameters_not_test_truth(load_code_module):
    module = load_code_module("code/ch02_optimization/mmse_vs_nn.py")
    y = np.array([-1., 0., 2.])
    reference = module.mmse_estimate(y, signal_variance=1., noise_variance=0.1)
    np.testing.assert_allclose(reference["estimate"], y / 1.1)
    assert reference["theoretical_mse"] == pytest.approx(0.1 / 1.1)


def test_mmse_network_mse_gradient_matches_finite_difference(load_code_module):
    module = load_code_module("code/ch02_optimization/mmse_vs_nn.py")
    model = module.SimpleEstimatorNN(hidden_dim=3, seed=7)
    x, y = np.array([[0.2], [0.7]]), np.array([0.1, 0.5])
    _, gradients = model.loss_and_gradients(x, y)
    for name, analytical in gradients.items():
        parameter = getattr(model, name)
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + 1e-6
            plus = np.mean((model.predict(x) - y)**2)
            parameter[index] = original - 1e-6
            minus = np.mean((model.predict(x) - y)**2)
            parameter[index] = original
            assert analytical[index] == pytest.approx((plus - minus) / 2e-6, rel=1e-5, abs=1e-8)


def test_mmse_selection_and_scores_use_independent_splits(load_code_module):
    module = load_code_module("code/ch02_optimization/mmse_vs_nn.py")
    result = module.run_experiment()
    splits = result["splits"]
    assert [len(splits[name]["y"]) for name in splits] == [500, 250, 500]
    assert len({data["seed"] for data in splits.values()}) == 3
    assert not np.array_equal(splits["train"]["y"], splits["test"]["y"])
    best = min(result["candidates"], key=lambda item: item["validation_mse"])
    assert result["learning_rate"] == best["learning_rate"]
    assert len(result["losses_nn"]) == result["epochs"] + 1
    for name, data in splits.items():
        prediction = result["model"].predict(data["y"][:, None])
        assert result["metrics"][name]["nn"] == pytest.approx(np.mean((prediction - data["s_true"])**2))
    # Replacing held-out test targets cannot change selected weights or predictions.
    original_generate = module.generate_signal
    def changed_test_targets(n_samples, snr_db, seed):
        truth, noise, observed, power = original_generate(n_samples, snr_db, seed)
        if seed == 44:
            truth = truth + 100
        return truth, noise, observed, power
    module.generate_signal = changed_test_targets
    changed = module.run_experiment()
    assert changed["candidates"] == result["candidates"]
    np.testing.assert_array_equal(changed["s_nn"], result["s_nn"])
    np.testing.assert_array_equal(changed["s_mmse"], result["s_mmse"])
