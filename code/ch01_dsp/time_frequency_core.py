"""Energy-normalized Ricker CWT using supported NumPy/SciPy operations."""

import numpy as np
from scipy.signal import convolve


def ricker_wavelet(width, length):
    """Sample psi(t / width) / sqrt(width) on a centered unit grid."""
    if not np.isfinite(width) or width <= 0:
        raise ValueError("width must be positive and finite")
    if type(length) is not int or length < 1:
        raise ValueError("length must be a positive integer")
    u = (np.arange(length) - (length - 1) / 2) / width
    amplitude = 2 / (np.sqrt(3 * width) * np.pi ** 0.25)
    return amplitude * (1 - u * u) * np.exp(-u * u / 2)


def ricker_cwt(samples, widths):
    """Real-valued CWT; truncate each kernel at approximately +/- 5 widths."""
    samples = np.asarray(samples, dtype=float)
    widths = np.asarray(widths, dtype=float)
    if (samples.ndim != 1 or not samples.size or not np.isfinite(samples).all()
            or widths.ndim != 1 or not widths.size
            or not np.isfinite(widths).all() or (widths <= 0).any()):
        raise ValueError("provide finite samples and positive finite widths")
    rows = []
    for width in widths:
        length = min(2 * int(np.ceil(5 * width)) + 1, 2 * len(samples) - 1)
        kernel = ricker_wavelet(width, length)
        rows.append(convolve(samples, kernel[::-1], mode="same"))
    return np.asarray(rows)


def ricker_peak_frequency(widths, sampling_rate):
    """Peak frequency of the continuous Ricker filter, in Hz (not a bin ID)."""
    widths = np.asarray(widths, dtype=float)
    if (not np.isfinite(sampling_rate) or sampling_rate <= 0
            or not np.isfinite(widths).all() or (widths <= 0).any()):
        raise ValueError("provide positive finite widths and sampling rate")
    return np.sqrt(2) * sampling_rate / (2 * np.pi * widths)
