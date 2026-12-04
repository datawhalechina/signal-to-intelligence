"""Run resampling and state-index examples as printed in the tutorial."""

from pathlib import Path
import re

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs/01_dsp/extensions'


def example(name):
    path = DOCS / name
    blocks = re.findall(r'```python\n(.*?)```', path.read_text(encoding='utf-8'), re.S)
    assert len(blocks) == 1
    scope = {}
    exec(compile(blocks[0], str(path), 'exec'), scope)
    return scope


def test_resampling_keeps_duration_and_suppresses_specific_alias():
    s = example('multirate_sampling.md')
    assert len(s['filtered']) / s['target_fs'] == len(s['x']) / s['fs'] == 1
    assert s['amplitudes']['raw'][1000] == pytest.approx(1, abs=1e-10)
    assert s['amplitudes']['filtered'][1000] < .01
    assert s['amplitudes']['filtered'][500] == pytest.approx(1, abs=.01)
    line = s['resample_poly'](s['x'], 1, 2, padtype='line')
    assert len(line) == 4000
    assert np.max(np.abs(line[:100] - s['filtered'][:100])) > 1e-5


def test_state_indices_match_impulse_and_general_inputs():
    s = example('linear_systems.md')
    for a, row in s['records'].items():
        np.testing.assert_allclose(row['state'], a ** np.arange(8))
        assert row['delayed'][0] == 0 and row['state'][0] == 1
    row = s['compare_recursions']([1, -2, 0, 3], .5, initial_output=2)
    np.testing.assert_allclose(row['direct'], [2, -1, -.5, 2.75])
    np.testing.assert_allclose(row['direct'], row['state'])
    np.testing.assert_allclose(row['before'], [2, 2, -1, -.5])


def test_same_time_feedback_satisfies_both_equations():
    s = example('linear_systems.md')
    for state, target, gain in [(0, 1, 1), (2, 3, .5), (-1, 2, 2)]:
        u = s['same_time_control'](state, target, gain)
        y = .5 * state + u
        assert u == pytest.approx(gain * (target - y))
    with pytest.raises(ValueError):
        s['same_time_control'](0, 1, -1)


def test_kalman_first_observation_uses_initial_prior_without_extra_prediction(load_code_module):
    m = load_code_module('code/ch01_dsp/stochastic_processes_demo.py')
    mean, cov, prior, prior_cov = m.kalman_filter([1, 0], [[.9]], [[1]], [[.1]], [[1]])
    assert prior[0] == 0 and prior_cov[0] == 1
    assert mean[0] == pytest.approx(.5) and cov[0] == pytest.approx(.5)
    assert prior[1] == pytest.approx(.45)
    assert prior_cov[1] == pytest.approx(.9**2 * .5 + .1)
    assert np.all(cov >= 0) and np.all(cov <= prior_cov)


def test_fixed_observations_stationary_distribution_and_reproducibility(load_code_module):
    m = load_code_module('code/ch01_dsp/stochastic_processes_demo.py')
    a, b = m.run_experiment(), m.run_experiment()
    np.testing.assert_array_equal(a['observations'], b['observations'])
    assert a['observations'][0] != 0
    np.testing.assert_allclose(a['stationary'] @ a['transition_matrix'], a['stationary'])
    np.testing.assert_allclose(a['distributions'][1], [.7, .2, .1])
    np.testing.assert_allclose(a['distributions'][-1], a['stationary'], atol=1e-10)
    for r, record in a['filters'].items():
        expected = m.kalman_filter(a['observations'], [[.9]], [[1]], [[.1]], [[r]])[0]
        np.testing.assert_array_equal(expected, record['mean'])
        assert record['gain'][0] == pytest.approx(1/(1+r))
        assert record['mse'] == pytest.approx(np.mean((record['mean']-a['truth'])**2))


def test_periodicity_and_ar_stationary_initialization(load_code_module):
    m = load_code_module('code/ch01_dsp/stochastic_processes_demo.py')
    p = np.array([[0., 1.], [1., 0.]])
    np.testing.assert_allclose(m.stationary_distribution(p), [.5, .5])
    np.testing.assert_array_equal(np.array([1, 0]) @ p @ p, [1, 0])
    rng = np.random.default_rng(17)
    expected_first = rng.normal(scale=2/np.sqrt(1-.7**2))
    values = m.generate_ar_process(.7, 100, sigma=2, rng=np.random.default_rng(17))
    assert values[0] == expected_first
    assert m.compute_acf(values, 10)[0] == 1


@pytest.mark.parametrize('case', ['matrix', 'ar', 'acf', 'variance', 'shape'])
def test_invalid_stochastic_inputs_fail_explicitly(load_code_module, case):
    m = load_code_module('code/ch01_dsp/stochastic_processes_demo.py')
    with pytest.raises(ValueError):
        if case == 'matrix': m.stationary_distribution([[.8, .1], [.1, .8]])
        elif case == 'ar': m.generate_ar_process(1.1, 10)
        elif case == 'acf': m.compute_acf(np.ones(30))
        elif case == 'variance': m.kalman_filter([1], [[1]], [[1]], [[0]], [[-1]])
        else: m.kalman_filter([1], np.eye(2), [[1]], [[0]], [[1]])


def test_printed_stochastic_example_reuses_the_corrected_script():
    scope = example('stochastic_processes.md')
    assert scope['first_mean'][0] == pytest.approx(.5)


def test_stochastic_import_does_not_reset_global_rng_or_write_files(load_code_module, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = np.random.get_state()
    load_code_module('code/ch01_dsp/stochastic_processes_demo.py')
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert not list(tmp_path.iterdir())


def test_dsp_review_statuses_and_image_source_are_current():
    inventory = (ROOT / 'docs/appendix/topic_review_inventory.md').read_text(encoding='utf-8')
    for name in ('multirate_sampling.md', 'linear_systems.md', 'stochastic_processes.md'):
        row = next(line for line in inventory.splitlines() if f'/extensions/{name})' in line)
        assert '| 专项已复核 |' in row
        assert 'test_dsp_topic_sequences.py' in row
    stochastic = (DOCS / 'stochastic_processes.md').read_text(encoding='utf-8')
    assert '../../public/assets/ch01_stochastic_processes.png' in stochastic
    assert '/assets/ch01_stochastic_processes.png)' not in stochastic.replace('../../public/assets/', '')
    assert '第0步直接校正' in stochastic
    assert stochastic.count(r'\begin{aligned}') == 3
    assert (DOCS / 'linear_systems.md').read_text(encoding='utf-8').count(r'\begin{aligned}') == 2
