"""Verify the appendix FFN formula in column and batched row layouts."""

from pathlib import Path

import numpy as np


APPENDIX = Path(__file__).resolve().parents[2] / "docs/appendix"


def test_ffn_uses_declared_column_vectors_and_equivalent_batch_layout():
    reference = (APPENDIX / "A_math_reference.md").read_text()
    assert r"\mathbf W_2\phi(\mathbf W_1\mathbf x+\mathbf b_1)+\mathbf b_2" in reference
    assert r"\mathbb R^{d_{ff}\times d}" in reference
    assert r"\mathbb R^{d\times d_{ff}}" in reference
    rng = np.random.default_rng(42)
    x, w1, w2 = rng.normal(size=(4, 1)), rng.normal(size=(7, 4)), rng.normal(size=(4, 7))
    b1, b2 = rng.normal(size=(7, 1)), rng.normal(size=(4, 1))
    column = w2 @ np.maximum(w1 @ x + b1, 0) + b2
    row = np.maximum(x.T @ w1.T + b1.T, 0) @ w2.T + b2.T
    assert column.shape == (4, 1)
    np.testing.assert_allclose(column.T, row)
