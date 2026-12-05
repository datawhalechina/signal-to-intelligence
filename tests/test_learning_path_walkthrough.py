"""Learning routes state actual prerequisites and executable comparison steps."""
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def test_temperature_practice_reuses_weights_and_changes_distributions():
    page = DOCS / "05_llm_basics/01_pretraining.md"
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
    assert 'prefix-temperature-practice' in page.read_text()
    assert 'greedy=False' in (DOCS / '05_llm_basics/README.md').read_text()


def test_application_minimum_task_has_alternative_deliverables():
    text = (DOCS / '06_llm_applications/README.md').read_text()
    assert '两条路线任选一条' in text
    assert '路线 A：记录两种提示的测试正确数' in text
    assert '路线 B：比较正常返回' in text
    assert '没有改善也如实记录' in text
    assert '保存一条提示改动后改善和一条退化的样本' not in text


def test_multimodal_routes_do_not_make_optional_training_a_prerequisite():
    text = (DOCS / '07_multimodal_llm/README.md').read_text()
    assert '也可直接进入 7.2' in text
    assert '小投影训练与' in text and '按需要选做' in text
    assert '再训练小投影器，最后' not in text
    architecture = (DOCS / '07_multimodal_llm/02_qwen_vl.md').read_text()
    for link in ('../04_transformer/04_architecture.md', '../05_llm_basics/01_pretraining.md#tiny-attention-lm'):
        assert link in architecture
    notebook_guide = (ROOT / 'notebooks/README.md').read_text()
    assert '第 6 章 Notebook 对应 RAG' in notebook_guide
    assert '第 7 章 Notebook 覆盖随机向量演示与可选投影训练' in notebook_guide
