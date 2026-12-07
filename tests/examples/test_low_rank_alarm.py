"""Run lesson 1.8 and compare the reconstructed readout with the alarm threshold."""
from pathlib import Path

import numpy as np

DOCS = Path(__file__).resolve().parents[2] / "docs"


def test_low_rank_energy_retention_does_not_guarantee_event_retention(run_doc_example):
    path = '01_dsp/08_matrix_decomposition.md'
    scope = run_doc_example(path, 'event_observation =')
    assert scope['relative_error'] < .0025
    assert scope['retained_energy'] > .9999
    np.testing.assert_array_equal(scope['event_before'], [8])
    assert scope['event_after'].size == 0
    assert np.linalg.matrix_rank(scope['event_observation']) == 2
    assert np.linalg.matrix_rank(scope['rank_one']) == 1
    np.testing.assert_allclose(scope['relative_error']**2, 1 - scope['retained_energy'], atol=1e-14)
    assert f"{scope['relative_error']:.5f}" in (DOCS / path).read_text()
    index = int(scope['event_before'][0])
    threshold = scope['event_threshold']
    before = scope['event_observation'][index, 1]
    after = scope['rank_one'][index, 1]
    assert after < threshold <= before
    svg = (DOCS / 'public/diagrams/ch01-svd-spike-threshold.svg').read_text()
    for plotted_value in (f"{before:.1f}", f"{after:.3f}", f"{threshold:g}"):
        assert plotted_value in svg
