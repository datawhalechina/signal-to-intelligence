"""SVM objectives, gradients and comparison contracts."""
import numpy as np
import pytest
import json
from pathlib import Path
import subprocess
import sys


def finite_gradient(function, values, step=1e-6):
    directions = np.eye(len(values)) * step
    return np.array([(function(values + d) - function(values - d)) / (2 * step) for d in directions])


def test_linear_and_kernel_objective_gradients(load_code_module):
    module = load_code_module('code/ch02_optimization/svm_kernel.py')
    x = np.array([[0., 1.], [1., -.5], [2., .3]])
    y = np.array([1., -1., 1.])
    w, b, penalty = np.array([.12, -.07]), .03, .8
    _, gradient, bias_gradient = module.linear_objective_gradient(x, y, w, b, penalty)
    expected = finite_gradient(lambda p: module.linear_objective_gradient(x, y, p, b, penalty)[0], w)
    np.testing.assert_allclose(gradient, expected, atol=1e-8)
    bias_expected = finite_gradient(lambda p: module.linear_objective_gradient(x, y, w, p[0], penalty)[0], np.array([b]))
    np.testing.assert_allclose([bias_gradient], bias_expected, atol=1e-8)
    kernel = module.rbf_kernel(x, x, gamma=.4)
    coefficients = np.array([.1, -.2, .05])
    loss, gradient, bias_gradient = module.kernel_objective_gradient(kernel, y, coefficients, b, penalty)
    expected = finite_gradient(lambda p: module.kernel_objective_gradient(kernel, y, p, b, penalty)[0], coefficients)
    np.testing.assert_allclose(gradient, expected, atol=1e-8)
    bias_expected = finite_gradient(lambda p: module.kernel_objective_gradient(kernel, y, coefficients, p[0], penalty)[0], np.array([b]))
    np.testing.assert_allclose([bias_gradient], bias_expected, atol=1e-8)
    assert loss > 0


def test_kernel_step_follows_reported_objective(load_code_module):
    module = load_code_module('code/ch02_optimization/svm_kernel.py')
    x = np.array([[0.], [1.], [2.]])
    y = np.array([1., -1., 1.])
    initial = np.random.RandomState(44).randn(3) * .01
    kernel = module.rbf_kernel(x, x, gamma=.5)
    loss, gradient, bias_gradient = module.kernel_objective_gradient(kernel, y, initial, 0., 1.)
    result, bias, losses, _ = module.train_kernel_svm(x, y, learning_rate=.01, epochs=1,
                                                    regularization=1., seed=42)
    np.testing.assert_allclose(result, initial - .01 * gradient)
    assert np.isclose(bias, -.01 * bias_gradient) and losses == [loss]


def test_numpy_models_share_observations_and_legacy_lambda_alias(load_code_module):
    module = load_code_module('code/ch02_optimization/svm_kernel.py')
    result = module.run_experiment(epochs=50, gamma=.8)
    np.testing.assert_array_equal(result['X_svm'], result['X_kernel'])
    np.testing.assert_array_equal(result['y_svm'], result['y_kernel'])
    assert result['data_kind'] == 'synthetic_training_demo' and result['gamma'] == .8
    x, y = module.generate_linear_svm_data()
    a = module.train_linear_svm(x, y, c=.2, epochs=1)
    b = module.train_linear_svm(x, y, regularization=.2, epochs=1)
    np.testing.assert_allclose(a[0], b[0])
    with pytest.raises(ValueError):
        module.train_kernel_svm(x, y, regularization=-1)
    for gamma in (0, -1, np.inf):
        with pytest.raises(ValueError):
            module.rbf_kernel(x, x, gamma=gamma)


def test_svc_selection_scaling_and_support_counts(load_code_module):
    pytest.importorskip('sklearn')
    module = load_code_module('code/ch02_optimization/svm_kernel.py')
    report, models = module.run_svc_comparison()
    x = np.asarray(report['data']['x'])
    groups = {name: set(ids) for name, ids in report['split'].items()}
    assert [len(groups[name]) for name in ('train', 'validation', 'test')] == [120, 40, 40]
    assert not (groups['train'] & groups['validation'] or groups['train'] & groups['test']
                or groups['validation'] & groups['test'])
    assert set.union(*groups.values()) == set(range(len(x)))
    assert all('test_accuracy' not in row for row in report['candidates'])
    for kernel, row in report['selected'].items():
        eligible = [i for i, c in enumerate(report['candidates']) if c['kernel'] == kernel]
        expected = max(eligible, key=lambda i: report['candidates'][i]['validation_accuracy'])
        assert row['candidate_index'] == expected
        assert row['support_count'] == len(row['support_ids'])
        assert set(row['support_ids']) <= groups['train']
        np.testing.assert_allclose(row['scaler_mean'], x[report['split']['train']].mean(axis=0))
        assert row['support_count'] == int(models[kernel].named_steps['svc'].n_support_.sum())


def test_test_labels_do_not_change_selected_svc_configuration(load_code_module, monkeypatch):
    pytest.importorskip('sklearn')
    module = load_code_module('code/ch02_optimization/svm_kernel.py')
    before, _ = module.run_svc_comparison()
    x, y = np.asarray(before['data']['x']), np.asarray(before['data']['y'])
    y[before['split']['test']] *= -1
    monkeypatch.setattr(module, 'generate_ring_data', lambda **kwargs: (x.copy(), y.copy()))
    monkeypatch.setattr(module, 'stratified_indices', lambda *args, **kwargs:
                        {k: np.asarray(v) for k, v in before['split'].items()})
    after, _ = module.run_svc_comparison()
    assert before['candidates'] == after['candidates']
    for kernel in before['selected']:
        first, second = before['selected'][kernel], after['selected'][kernel]
        assert first['candidate_index'] == second['candidate_index']
        assert np.isclose(second['test_accuracy'], 1 - first['test_accuracy'])


def test_workflow_cli_saves_metrics_and_refuses_overwrite(tmp_path):
    pytest.importorskip('sklearn')
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / 'comparison'
    command = [sys.executable, 'code/ch02_optimization/svm_kernel.py', '--workflow', '--output-dir', str(output)]
    subprocess.run(command, cwd=root, capture_output=True, text=True, check=True)
    report = json.loads((output / 'metrics.json').read_text())
    assert report['data_kind'] == 'measured_synthetic_svc'
    assert set(report['selected']) == {'linear', 'rbf'}
    assert (output / 'comparison.png').stat().st_size > 0
    before = (output / 'metrics.json').read_bytes()
    rerun = subprocess.run(command, cwd=root, capture_output=True, text=True)
    assert rerun.returncode and 'choose a new output directory' in rerun.stderr
    assert (output / 'metrics.json').read_bytes() == before


def test_numpy_figure_colors_match_class_labels(load_code_module, monkeypatch, tmp_path):
    from matplotlib.colors import to_rgb
    module = load_code_module('code/ch02_optimization/svm_kernel.py')
    figures = []
    close = module.plt.close
    def capture(figure):
        figures.append(figure)
        close(figure)
    monkeypatch.setattr(module.plt, 'close', capture)
    result = module.run_experiment(epochs=10)
    module.plot_results(result, tmp_path / 'boundaries.png')
    figure = next(f for f in figures if hasattr(f, 'axes') and len(f.axes) == 4)
    for axis in (figure.axes[0], figure.axes[2]):
        colors = np.vstack([c.get_facecolors() for c in axis.collections])
        np.testing.assert_allclose(colors[:2, :3], [to_rgb('lightcoral'), to_rgb('lightblue')])
