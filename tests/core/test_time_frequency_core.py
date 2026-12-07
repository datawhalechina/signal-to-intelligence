"""Check Ricker wavelet normalization, frequency and CWT shape."""
import numpy as np
import pytest


def test_wavelet_energy_and_frequency_axis(load_code_module):
    core = load_code_module("code/ch01_dsp/time_frequency_core.py")
    for width in (4.0, 8.0, 16.0):
        kernel = core.ricker_wavelet(width, 1025)
        assert np.isclose(np.sum(kernel ** 2), 1, atol=1e-8)
        frequencies = np.fft.rfftfreq(16384, d=1 / 1000)
        observed = frequencies[np.argmax(abs(np.fft.rfft(kernel, 16384)))]
        expected = core.ricker_peak_frequency(width, 1000)
        assert abs(observed - expected) < 0.1


def test_cwt_shape_and_impulse_response(load_code_module):
    core = load_code_module("code/ch01_dsp/time_frequency_core.py")
    x = np.zeros(257)
    x[128] = 1
    widths = np.array([4.0, 8.0])
    result = core.ricker_cwt(x, widths)
    assert result.shape == (2, len(x))
    assert np.isfinite(result).all()
    for row, width in zip(result, widths):
        assert np.isclose(np.sum(row ** 2), 1, atol=1e-8)
        assert np.allclose(row, row[::-1])
        assert np.argmax(row) == 128


@pytest.mark.parametrize("samples,widths", [([], [2]), ([1], [0]), ([np.nan], [2])])
def test_cwt_rejects_invalid_inputs(load_code_module, samples, widths):
    core = load_code_module("code/ch01_dsp/time_frequency_core.py")
    with pytest.raises(ValueError):
        core.ricker_cwt(samples, widths)
