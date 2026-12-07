"""Check the fixed mask IoU and token perplexity examples."""
import ast
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'


def test_segmentation_deliverable_has_fixed_truth_and_exact_counts():
    path = DOCS / '03_deep_learning_fast/04_image_segmentation.md'
    blocks = re.findall(r'```python\n(.*?)```', path.read_text(), re.DOTALL)
    code = next(block for block in blocks if 'mask_counts = {}' in block)
    scope = {}
    exec(compile(code, str(path), 'exec'), scope)
    assert int(scope['true_mask'].sum()) == 28
    assert scope['mask_counts']['box_fill'] == {'tp': 28, 'fp': 36, 'fn': 0, 'iou': .4375}
    assert scope['mask_counts']['perturbed_mask'] == {'tp': 24, 'fp': 4, 'fn': 4, 'iou': .75}


def test_perplexity_interpretation_distinguishes_geometric_average():
    page = (DOCS / '05_llm_basics/06_evaluation.md').read_text()
    section, = (part for part in re.split(r'(?m)^#{1,6}[ \t]+', page)
                if r'\operatorname{PPL}=\exp' in part)
    examples = re.findall(r'`(\[\d+\.\d+,\s*\d+\.\d+\])`', section)
    assert len(examples) == 2
    first, second = (np.array(ast.literal_eval(values)) for values in examples)
    first_ppl, second_ppl = (np.exp(-np.log(values).mean()) for values in (first, second))
    assert first.mean() > second.mean()
    assert first_ppl > second_ppl
    assert all(str(round(ppl, 2)) in section for ppl in (first_ppl, second_ppl))
