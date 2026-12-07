"""Execute the documented finite-difference check against the training code."""

from pathlib import Path
import re

import numpy as np


def test_linear_gradient_example_checks_accuracy_separately_from_finiteness():
    path = Path(__file__).resolve().parents[2] / "docs/02_optimization/04_numerical_methods.md"
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.S)
    code = next(block for block in blocks if "gradient_checks = " in block)
    scope = {}
    exec(compile(code, str(path), "exec"), scope)

    np.testing.assert_allclose(scope["analytic"], [-23 / 6, -3.5])
    np.testing.assert_array_equal(scope["theta"], [0.5, -0.25])
    checks = scope["gradient_checks"]
    assert [step for step, *_ in checks] == [1e-2, 1e-5, 1e-16]
    for _, numeric, finite, error in checks[:2]:
        assert finite and error < 1e-8
        np.testing.assert_allclose(numeric, scope["analytic"], atol=1e-8)
    _, _, finite, error = checks[-1]
    assert finite and error > 1e-2
