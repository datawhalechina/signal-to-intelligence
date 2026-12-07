"""Run the matched-filter demonstration and verify its alignment."""

from pathlib import Path
from runpy import run_path

import numpy as np


def test_detection_demo_matches_aligned_inner_product_and_localizes_delay(tmp_path, monkeypatch):
    import matplotlib
    import matplotlib.pyplot as plt

    script = Path(__file__).resolve().parents[2] / "code/ch01_dsp/signal_detection.py"
    monkeypatch.chdir(tmp_path)
    (tmp_path / "assets").mkdir()
    with matplotlib.rc_context():
        try:
            demo = run_path(str(script))
        finally:
            plt.close("all")

    # Asymmetric, complex samples catch a missing conjugation or a double reversal.
    template = np.array([1 + 2j, 2 - 1j, 4 + 1j])
    response, lags = demo["matched_filter"](template, template)
    np.testing.assert_allclose(response[lags == 0].item(), np.vdot(template, template))

    observation = np.pad(template, (4, 3))
    response, lags = demo["matched_filter"](observation, template)
    assert lags[np.argmax(response.real)] == 4
    np.testing.assert_allclose(response[lags == 4].item(), np.vdot(template, template))
    np.testing.assert_allclose(demo["correlation"], demo["mf_scores"][demo["lags"] == 0].item())

    assert (tmp_path / "assets/ch01_signal_detection.png").is_file()
    assert (tmp_path / "assets/ch01_detection_performance.png").is_file()
