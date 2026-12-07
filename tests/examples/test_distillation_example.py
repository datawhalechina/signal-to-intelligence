"""Check the documented distillation loss and gradient numerically."""

import math
from pathlib import Path
import re


LESSON = Path(__file__).resolve().parents[2] / "docs/08_llm_engineering/01_quantization_distillation.md"


def test_distillation_example_matches_finite_difference_and_zero_kl():
    text = LESSON.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    assert len(blocks) == 1
    scope = {}
    exec(compile(blocks[0], "distillation_example", "exec"), scope)
    assert scope["kl"] > 0
    teacher, student = scope["teacher"], scope["student"]
    logits = [math.log(q) for q in student]

    def loss(z):
        partition = sum(math.exp(value) for value in z)
        return -sum(p * (value - math.log(partition)) for p, value in zip(teacher, z))

    for index, expected in enumerate(scope["logit_gradient"]):
        plus, minus = logits.copy(), logits.copy()
        plus[index] += 1e-6
        minus[index] -= 1e-6
        numeric = (loss(plus) - loss(minus)) / 2e-6
        assert math.isclose(numeric, expected, abs_tol=1e-9)
    same = {}
    equal_example, replacements = re.subn(r"(?m)^student\s*=.*$", "student = teacher", blocks[0])
    assert replacements == 1
    exec(compile(equal_example, "equal_teacher_and_student", "exec"), same)
    assert same["kl"] == 0
    assert same["logit_gradient"] == (0, 0, 0)
