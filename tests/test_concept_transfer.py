"""Check mathematical bridges without equating different learning tasks."""
from pathlib import Path
import re

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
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
    text = (DOCS / '01_dsp/01_signals.md').read_text()
    assert '失去时间信息（不知道什么时候出现这个频率）' not in text
    assert '完整复数系数' in text


def test_dsp_comparisons_keep_parameter_sources_and_quantization_conditions():
    filters = (DOCS / '01_dsp/03_filters.md').read_text()
    fourier = (DOCS / '01_dsp/02_fourier.md').read_text()
    noise = (DOCS / '01_dsp/05_random_signals.md').read_text()
    features = (DOCS / '01_dsp/08_matrix_decomposition.md').read_text()
    assert 'DSP 中的滤波器是手工设计的' not in filters
    assert '自适应估计' in filters
    assert '两者都在用周期结构表示序列中的位置信息' not in fourier
    assert '计算输入在频率基上的系数' in fourier
    assert '误差与输入的关系' in noise
    assert '局部梯度方向' in features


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


def test_low_rank_energy_retention_does_not_guarantee_event_retention():
    scope = example('01_dsp/08_matrix_decomposition.md', 'event_observation =')
    assert scope['relative_error'] < .0025
    assert scope['retained_energy'] > .9999
    np.testing.assert_array_equal(scope['event_before'], [8])
    assert scope['event_after'].size == 0
    assert np.linalg.matrix_rank(scope['event_observation']) == 2
    assert np.linalg.matrix_rank(scope['rank_one']) == 1
    np.testing.assert_allclose(scope['relative_error']**2, 1 - scope['retained_energy'], atol=1e-14)


def test_transfer_examples_have_overview_and_glossary_entrypoints():
    overview = (DOCS / '00_introduction/03_overview.md').read_text()
    glossary = (DOCS / 'appendix/G_glossary.md').read_text()
    for anchor in ('#lms-update', '#map-regularization', '#retrieval-rejection'):
        assert anchor in overview and anchor in glossary
    assert '#task-information-retention' in overview
    for term in ('最小均方算法', '指数移动平均', '先验分布', '后验分布', '正则化', '判决阈值'):
        assert f'**{term}**' in glossary


def test_qk_example_separates_norm_direction_and_retrieved_content():
    scope = example('04_transformer/01_attention.md', 'matching_query =')
    np.testing.assert_allclose(scope['dot_scores'], [1., 0., 10.])
    np.testing.assert_allclose(scope['cosine_scores'], [1., 0., 1.])
    weights = scope['attention_weights']
    assert weights.sum() == 1 and weights[2] > weights[0] > weights[1]
    np.testing.assert_allclose(scope['matching_output'], weights @ scope['matching_values'])
    assert not np.allclose(scope['matching_output'], scope['changed_output'])


def test_sensor_fusion_uses_variance_and_handles_missing_readings():
    scope = example('07_multimodal_llm/02_qwen_vl.md', 'fused_temperature =')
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
    scope = example('07_multimodal_llm/03_high_resolution.md', 'sampling_image =')
    assert scope['sampling_image'].mean() == 0
    np.testing.assert_array_equal(scope['point_sampled'], np.ones((16, 16)))
    np.testing.assert_array_equal(scope['block_average'], np.zeros((16, 16)))
    assert scope['flattened_patches'].shape == (256, 4)
    np.testing.assert_array_equal(scope['restored_image'], scope['sampling_image'])
    assert scope['flattened_patches'].size == scope['sampling_image'].size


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


def test_second_transfer_batch_has_links_from_existing_concepts():
    overview = (DOCS / '00_introduction/03_overview.md').read_text()
    glossary = (DOCS / 'appendix/G_glossary.md').read_text()
    for anchor in ('#correlation-and-qk', '#sensor-fusion-and-attention',
                   '#sampling-and-patches', '#probability-calibration'):
        assert anchor in overview
    assert '**混叠**' in glossary and '**概率校准**' in glossary
    assert '#sensor-fusion-and-attention' in glossary
    assert '#correlation-and-qk' in (DOCS / '01_dsp/06_signal_detection.md').read_text()


def test_fusion_definition_uses_task_outputs_not_encoding_alone():
    page = (DOCS / '07_multimodal_llm/02_qwen_vl.md').read_text()
    late = next(line for line in page.splitlines() if line.startswith('| 晚期融合 |'))
    assert '任务分数或预测' in late and '组合决策' in late
    assert '各模态先独立编码' not in late
    assert 'BLIP' in page and '属于这里的中间交互' in page


def test_attention_and_filter_summaries_preserve_operating_conditions():
    attention = (DOCS / '04_transformer/01_attention.md').read_text()
    heads = (DOCS / '04_transformer/02_multihead.md').read_text()
    bridge = (DOCS / 'public/diagrams/ch01-03-information-processing-bridge.svg').read_text()
    filters = (DOCS / '01_dsp/03_filters.md').read_text()
    assert '用全局并行关系建模替代串行递推' not in attention
    assert '训练并行与生成时序分别看待' in attention
    assert '统计独立' in heads and '一个独立的注意力子模块' not in heads
    assert '动态选择全局信息' not in bridge
    assert '训练可并行；自回归输出逐步生成' in bridge
    assert '同频段的目标细节' in filters
