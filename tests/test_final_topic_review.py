"""Numerical evidence for the last four scoped topic reviews."""

from pathlib import Path
import re

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'


def run_example(relative, monkeypatch):
    monkeypatch.chdir(ROOT)
    path = DOCS / relative
    text = path.read_text(encoding='utf-8')
    assert not any(ord(c) < 32 and c not in '\n\t' for c in text)
    blocks = re.findall(r'```python\n(.*?)```', text, re.S)
    assert len(blocks) == 1
    scope = {}
    exec(compile(blocks[0], str(path), 'exec'), scope)
    return scope


def test_music_real_and_complex_dimensions_and_peaks(monkeypatch):
    s = run_example('01_dsp/extensions/subspace_frequency_estimation.md', monkeypatch)
    for key, dimension in [('complex_result', 2), ('real_result', 4)]:
        result = s[key]
        assert result['signal_dimension'] == dimension
        np.testing.assert_allclose(result['estimated_frequencies'], s['truth'], atol=.001)
        np.testing.assert_allclose(result['second_moment'], result['second_moment'].conj().T)
        assert result['snapshot_count'] == 193
    wrong = s['demo'].music_frequency_estimate(s['observation'], 1)
    assert len(wrong['estimated_frequencies']) == 1


@pytest.mark.parametrize('kwargs', [dict(signal_count=0), dict(window_size=4),
    dict(frequencies=[.1, .1, .2]), dict(model='other'), dict(min_separation=0)])
def test_music_invalid_model_and_grid_rejected(load_code_module, kwargs):
    m = load_code_module('code/ch01_dsp/music_algorithm.py')
    with pytest.raises(ValueError):
        m.music_frequency_estimate(np.ones(50), **{'signal_count': 2, 'model': 'real', **kwargs})


def test_bound_comparison_distinguishes_bias_and_identifiability(monkeypatch):
    s = run_example('01_dsp/extensions/estimation_bounds.md', monkeypatch)
    result = s['result']
    assert result['bayes_theory_mse'] < result['crb']
    assert result['bayes_statistics']['mse'] == pytest.approx(result['bayes_theory_mse'], rel=.05)
    stats = result['bayes_statistics']
    assert stats['mse'] == pytest.approx(stats['variance'] + stats['bias']**2)
    far = s['demo'].run_experiment(n_samples=8, noise_variance=1, n_trials=20000,
                                    true_amplitude=2, prior_mean=0, prior_variance=.25)
    assert far['bayes_theory_mse'] > far['crb']
    assert np.linalg.matrix_rank(s['joint_information']) == 1


def test_conditioning_is_separated_from_oversized_step(monkeypatch):
    s = run_example('02_optimization/extensions/convex_analysis.md', monkeypatch)
    records = s['result']['conditions']
    for row in records.values():
        assert row['step'] == pytest.approx(1/row['L'])
        assert np.all(np.diff(row['loss']) <= 1e-10)
    assert s['result']['unstable'][1][-1] > 1e10
    assert np.linalg.norm(records[10]['matrix'] @ records[100]['matrix']
                          - records[100]['matrix'] @ records[10]['matrix']) < 1e-9
    assert s['dual_values'][1] == .5
    assert np.linalg.eigvalsh(s['joint_hessian'])[0] == -1


def test_geometry_depth_sensitivity_and_scale_ambiguity(monkeypatch):
    s = run_example('03_deep_learning_fast/extensions/vision_geometry_and_3d.md', monkeypatch)
    np.testing.assert_allclose([r['depth_m'] for r in s['rows']], [2, 4, 8, 16])
    np.testing.assert_allclose([r['max_depth_error_m'] for r in s['rows']],
                               [.02531646, .1025641, .42105263, 1.77777778], atol=1e-7)
    assert len(s['scale_checks']) == 2 and max(s['scale_checks']) < 1e-10


def test_small_loss_change_does_not_imply_small_gradient(load_code_module):
    m = load_code_module('code/ch02_optimization/convex_analysis_demo.py')
    points, losses = m.gradient_descent(m.convex_function, m.grad_convex, 1., 1e-12, 10)
    assert len(points) == 11 and np.max(np.abs(np.diff(losses))) < 1e-6
    assert abs(m.grad_convex(points[-1])) > 1
    with pytest.raises(ValueError):
        m.gradient_descent(m.convex_function, m.grad_convex, 1., learning_rate=float('nan'))


@pytest.mark.parametrize('script', ['code/ch01_dsp/music_algorithm.py',
                                   'code/ch02_optimization/convex_analysis_demo.py'])
def test_reviewed_script_imports_do_not_run_plots_or_reset_rng(load_code_module, tmp_path, monkeypatch, script):
    monkeypatch.chdir(tmp_path)
    before = np.random.get_state()
    load_code_module(script)
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert not list(tmp_path.iterdir())


def test_topic_review_closes_scoped_items_and_keeps_legacy_anchors():
    inventory = (DOCS / 'appendix/topic_review_inventory.md').read_text(encoding='utf-8')
    names = ['subspace_frequency_estimation.md', 'estimation_bounds.md',
             'convex_analysis.md', 'vision_geometry_and_3d.md']
    for name in names:
        row = next(line for line in inventory.splitlines() if f'/extensions/{name})' in line)
        assert '| 专项已复核 |' in row and 'test_final_topic_review.py' in row
    paths = {'01_dsp/extensions/subspace_frequency_estimation.md':
              ['music算法-multiple-signal-classification',
               'esprit算法-estimation-of-signal-parameters-via-rotational-invariance-techniques'],
             '01_dsp/extensions/estimation_bounds.md': ['定义', '接近crb的条件'],
             '02_optimization/extensions/convex_analysis.md': ['凸集', '凸函数', '对偶问题']}
    for relative, anchors in paths.items():
        text = (DOCS / relative).read_text(encoding='utf-8')
        for anchor in anchors:
            assert '{#' + anchor + '}' in text
