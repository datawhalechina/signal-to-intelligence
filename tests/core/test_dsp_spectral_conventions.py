"""Check frequency signs using complex signals, not only even real spectra."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def periodic_correlation(x):
    return np.array([np.mean(np.roll(x, -k) * x.conj()) for k in range(len(x))])


def test_positive_frequency_and_correlation_spectrum_agree():
    n = np.arange(128)
    x = np.exp(2j * np.pi * 16 * n / len(n))
    spectrum = np.fft.fft(periodic_correlation(x))
    assert np.argmax(abs(np.fft.fft(x))) == np.argmax(spectrum.real) == 16
    assert np.max(abs(spectrum.imag)) < 1e-10
    assert spectrum.real.min() > -1e-10


def test_complex_filter_correlation_and_power_gain_agree():
    x = np.exp(2j * np.pi * np.arange(128) / 4)
    h = np.array([1, 1j])
    y = sum(coefficient * np.roll(x, m) for m, coefficient in enumerate(h))
    rx, ry = periodic_correlation(x), periodic_correlation(y)
    predicted = sum(h[a] * h[b].conjugate() * np.roll(rx, a - b)
                    for a in range(len(h)) for b in range(len(h)))
    assert np.allclose(ry, predicted)
    assert np.allclose(np.fft.fft(ry), abs(np.fft.fft(h, len(x))) ** 2 * np.fft.fft(rx))
    assert np.isclose(ry[0].real, 4)


def test_first_difference_has_quadratic_low_frequency_power_gain():
    n = 1024
    omega = 2 * np.pi * np.fft.fftfreq(n)
    power_gain = abs(np.fft.fft([1, -1], n)) ** 2
    np.testing.assert_allclose(power_gain, 4 * np.sin(omega / 2) ** 2, atol=1e-14)
    assert power_gain[0] == 0
    np.testing.assert_allclose(power_gain[2] / power_gain[1], 4, rtol=1e-4)

    text = (ROOT / "docs/01_dsp/05_random_signals.md").read_text()
    assert r"4\sin^2(\omega/2)" in text
    assert "不能直接套用宽平稳过程的 PSD 公式" in text


def test_finite_biased_estimate_uses_valid_pairs_and_conjugation():
    x = np.array([1 + 1j, 2 - 1j, -1 + 2j, 3j])
    estimate = np.array([np.sum(x[k:] * x[:len(x) - k].conj()) / len(x)
                         for k in range(len(x))])
    reference = np.correlate(x, x, mode="full") / len(x)
    assert np.allclose(estimate, reference[len(x) - 1:])
    assert np.allclose(reference[:len(x) - 1], estimate[1:][::-1].conj())
    assert np.isclose(estimate[0], np.mean(abs(x) ** 2))


def test_documentation_keeps_the_matching_lag_and_fourier_conventions():
    text = (ROOT / "docs/01_dsp/05_random_signals.md").read_text()
    filtering = (ROOT / "docs/01_dsp/extensions/stochastic_processes.md").read_text()
    assert r"\mathbb E[x(t+\tau)x^*(t)]" in text
    assert "extensions/stochastic_processes.md#卷积怎样改变随机信号的统计特性" in text
    assert r"R_x(\tau-m_1+m_2)" in filtering
    assert "输入 $x[n]$ 宽平稳" in filtering
    assert r"\sum_{n=0}^{N-1-k}x[n+k]x^*[n]" in text
    assert r"\mathbb E[x(t)x^*(t+\tau)]" not in text
    reference = (ROOT / "docs/appendix/A_math_reference.md").read_text()
    assert r"R_x[k]=\mathbb E[x[n+k]x^*[n]]" in reference
    assert r"R_x[k]e^{-j\omega k}" in reference
    assert r"\frac1{\sqrt{|a|}}" in reference
