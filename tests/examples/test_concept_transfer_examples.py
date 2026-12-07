"""Verify the numerical examples that connect signal processing and learning."""
from pathlib import Path
import re

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'


def example(relative, marker):
    path = DOCS / relative
    blocks = re.findall(r'```python\n(.*?)```', path.read_text(), re.DOTALL)
    selected = [block for block in blocks if marker in block]
    assert len(selected) == 1
    scope = {}
    exec(compile(selected[0], str(path), 'exec'), scope)
    return scope


def test_complex_spectrum_preserves_sequence_while_magnitude_can_hide_shift():
    signal = np.array([0., 1., 0., 2., -1., 0., 0., 0.])
    shifted = np.roll(signal, 3)
    spectrum = np.fft.fft(signal)
    np.testing.assert_allclose(np.fft.ifft(spectrum).real, signal, atol=1e-14)
    np.testing.assert_allclose(abs(spectrum), abs(np.fft.fft(shifted)), atol=1e-14)
    assert not np.allclose(spectrum, np.fft.fft(shifted))


def test_lms_documented_step_matches_implementation(load_code_module):
    scope = example('02_optimization/02_adaptive_optimizers.md', 'lms_input =')
    np.testing.assert_allclose(scope['gradient'], [-6., -12.])
    np.testing.assert_allclose(scope['updated'], [.3, .6])
    module = load_code_module('code/ch02_optimization/lms_vs_adam.py')
    fitted, losses = module.train_lms(scope['lms_input'][None, :], np.array([scope['target']]),
                                     learning_rate=scope['learning_rate'], epochs=1)
    np.testing.assert_allclose(fitted, scope['updated'])
    np.testing.assert_allclose(losses, [2.25])


def test_gradient_smoothing_preserves_constant_input_and_exposes_lag():
    scope = example('02_optimization/02_adaptive_optimizers.md', 'smoothing_results = {}')
    for beta, values in scope['smoothing_results'].items():
        np.testing.assert_allclose(values[:8], np.ones(8))
        np.testing.assert_allclose(values[8:], -1 + 2 * beta ** np.arange(1, 13))
    assert np.flatnonzero(scope['smoothing_results'][.5][8:] < 0)[0] + 1 == 2
    assert np.flatnonzero(scope['smoothing_results'][.9][8:] < 0)[0] + 1 == 7


def test_map_and_l2_example_use_same_prior_and_loss_normalization():
    scope = example('02_optimization/05_linear_logistic_regression.md', 'map_inputs =')
    x, y = scope['map_inputs'], scope['targets']
    w, mu = scope['map_weights'], scope['prior_mean']
    np.testing.assert_allclose(w, scope['posterior_mean'])
    residual = x @ w - y
    sum_gradient = 2 * x.T @ residual + 2 * scope['penalty_sum'] * (w - mu)
    mean_gradient = 2 * x.T @ residual / len(y) + 2 * scope['penalty_mean'] * (w - mu)
    np.testing.assert_allclose(sum_gradient, np.zeros(2), atol=1e-14)
    np.testing.assert_allclose(mean_gradient, np.zeros(2), atol=1e-14)
    assert scope['penalty_sum'] == .25
    assert scope['penalty_mean'] == .25 / 3
    assert not np.allclose(w, np.linalg.solve(x.T @ x + .25 * np.eye(2), x.T @ y))


def test_retrieval_thresholds_use_separate_known_and_no_match_denominators():
    scope = example('07_multimodal_llm/01_vision_language.md', 'rejection_results = {}')
    rows = list(scope['rejection_results'].values())
    assert [row['accepted'] for row in rows] == [6, 4, 1]
    assert [row['correct_accepts'] for row in rows] == [4, 3, 1]
    assert [row['known_match_recall'] for row in rows] == [1., .75, .25]
    assert [row['no_match_false_accept_rate'] for row in rows] == [1., .5, 0.]
    assert scope['known'].sum() == 4
    assert (~scope['known']).sum() == 2
    # An accepted wrong first candidate must not count as a correct match.
    scores = scope['rejection_scores'].copy()
    scores[0] = [.2, .96, .1]
    correct = (scores.max(1) >= .7) & (scores.argmax(1) == scope['relevant_candidate'])
    assert not correct[0] and correct[scope['known']].mean() == .5


def test_swapping_equal_length_tones_keeps_full_magnitude_but_changes_first_half():
    sample_rate = 100
    times = np.arange(5 * sample_rate) / sample_rate
    low = np.sin(2 * np.pi * 10 * times)
    high = np.sin(2 * np.pi * 20 * times)
    a, b = np.r_[low, high], np.r_[high, low]
    np.testing.assert_allclose(abs(np.fft.rfft(a)), abs(np.fft.rfft(b)), atol=1e-12)
    half_frequencies = np.fft.rfftfreq(times.size, 1 / sample_rate)
    peaks = [half_frequencies[np.abs(np.fft.rfft(x[:times.size])).argmax()] for x in (a, b)]
    assert peaks == [10, 20]


def test_qk_example_separates_norm_direction_and_retrieved_content():
    scope = example('04_transformer/01_attention.md', 'matching_query =')
    np.testing.assert_allclose(scope['dot_scores'], [1., 0., 10.])
    np.testing.assert_allclose(scope['cosine_scores'], [1., 0., 1.])
    weights = scope['attention_weights']
    assert weights.sum() == 1 and weights[2] > weights[0] > weights[1]
    np.testing.assert_allclose(scope['matching_output'], weights @ scope['matching_values'])
    assert not np.allclose(scope['matching_output'], scope['changed_output'])


def test_sensor_fusion_uses_variance_and_handles_missing_readings():
    scope = example('07_multimodal_llm/03_multimodal_architecture.md', 'fused_temperature =')
    estimate, variance, weights = scope['fused_temperature']
    assert np.isclose(estimate, 20.4) and np.isclose(variance, .9)
    np.testing.assert_allclose(weights, [.9, .1])
    assert np.isclose(variance, np.sum(weights**2 * [1., 9.]))
    estimate, variance, weights = scope['missing_temperature']
    assert estimate == 20 and variance == 1
    np.testing.assert_allclose(weights, [1.])
    fuse = scope['fuse_temperature']
    for readings, variances in (([np.nan], [1]), ([20], [0]), ([20], [np.inf]),
                               ([20, 24], [1]), ([np.inf], [1])):
        with pytest.raises(ValueError):
            fuse(readings, variances)


def test_sampling_example_distinguishes_aliasing_from_patch_rearrangement():
    scope = example('07_multimodal_llm/04_high_resolution.md', 'sampling_image =')
    assert scope['sampling_image'].mean() == 0
    np.testing.assert_array_equal(scope['point_sampled'], np.ones((16, 16)))
    np.testing.assert_array_equal(scope['block_average'], np.zeros((16, 16)))
    assert scope['flattened_patches'].shape == (256, 4)
    np.testing.assert_array_equal(scope['restored_image'], scope['sampling_image'])
    assert scope['flattened_patches'].size == scope['sampling_image'].size


def test_full_rank_patch_projection_recovers_input_while_square_rank_deficient_map_cannot():
    inputs = np.array([[1., 2., 3., 4.], [1., 2., 3., 8.]])
    full_rank = np.vstack([np.eye(4), np.zeros((2, 4))])
    projected = inputs @ full_rank.T
    np.testing.assert_allclose(projected @ np.linalg.pinv(full_rank).T, inputs)
    deficient = np.diag([1., 1., 1., 0.])
    assert deficient.shape == (4, 4) and np.linalg.matrix_rank(deficient) == 3
    np.testing.assert_array_equal(inputs[0] @ deficient.T, inputs[1] @ deficient.T)


def test_temperature_example_changes_probability_scores_not_accuracy():
    scope = example('05_llm_basics/06_evaluation.md', 'calibration_results = {}')
    baseline, scaled = scope['calibration_results'][1.], scope['calibration_results'][2.]
    assert baseline['accuracy'] == scaled['accuracy'] == 4 / 6
    assert scaled['brier'] < baseline['brier']
    assert scaled['nll'] < baseline['nll']
    assert baseline['mean_confidence'] > scaled['mean_confidence'] > scaled['accuracy']
    for temperature, row in scope['calibration_results'].items():
        z = scope['calibration_logits'] / temperature
        p = 1 / (1 + np.exp(-z))
        y = scope['calibration_labels']
        expected_nll = -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))
        assert np.isclose(row['nll'], expected_nll)
