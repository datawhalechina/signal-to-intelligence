"""Execute the LLM lessons' sampling and data-mixture examples."""

from pathlib import Path
import re

import numpy as np


DOCS = Path(__file__).resolve().parents[2] / "docs"


def test_temperature_practice_reuses_weights_and_changes_distributions():
    page = DOCS / "05_llm_basics/extensions/tokenization_and_sampling.md"
    blocks = re.findall(r"```python\n(.*?)```", page.read_text(), re.DOTALL)
    block = next(code for code in blocks if 'for temperature in (0.5, 1.0, 2.0)' in code)
    scope = {}
    exec(compile(block, str(page), 'exec'), scope)
    model = scope['model']
    before = {name: value.copy() for name, value in vars(model).items() if isinstance(value, np.ndarray)}
    traces = []
    for temperature in (0.5, 1.0, 2.0):
        _, trace = model.generate(prefix='<bos> red signal', greedy=False,
                                  temperature=temperature, seed=42)
        traces.append(trace)
        np.testing.assert_allclose(trace[0]['probabilities'].sum(), 1)
    assert not np.allclose(traces[0][0]['probabilities'], traces[-1][0]['probabilities'])
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(model, name), value)
    assert 'greedy=False' in block


def test_data_mixture_exercise_reallocates_tokens_without_changing_budget():
    page = DOCS / "05_llm_basics/02_training_data.md"
    block, = re.findall(r"```python\n(.*?)```", page.read_text(), re.DOTALL)
    scope = {}
    exec(compile(block, str(page), "exec"), scope)
    changes = (scope["candidate"] - scope["baseline"]["token_shares"]) * scope["budget"] / 100
    np.testing.assert_array_equal(changes, [-100_000, 0, 100_000, 0, 0])
    np.testing.assert_array_equal(scope["baseline"]["token_shares"], [42, 18, 14, 11, 15])
    np.testing.assert_array_equal(scope["candidate"], [32, 18, 24, 11, 15])
    np.testing.assert_array_equal(scope["baseline"]["target_metric"], [61, 69, 66, 71])
    assert scope["token_counts"].sum() == scope["budget"]
