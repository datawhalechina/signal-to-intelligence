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



def test_low_rank_energy_retention_does_not_guarantee_event_retention():
    scope = example('01_dsp/08_matrix_decomposition.md', 'event_observation =')
    assert scope['relative_error'] < .0025
    assert scope['retained_energy'] > .9999
    np.testing.assert_array_equal(scope['event_before'], [8])
    assert scope['event_after'].size == 0
    assert np.linalg.matrix_rank(scope['event_observation']) == 2
    assert np.linalg.matrix_rank(scope['rank_one']) == 1
    np.testing.assert_allclose(scope['relative_error']**2, 1 - scope['retained_energy'], atol=1e-14)
