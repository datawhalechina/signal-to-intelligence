"""Run the dimension/sequence illustration; it is not model inference."""
from pathlib import Path
import re

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "docs/07_multimodal_llm"


@pytest.fixture
def tensors():
    path = ROOT / "02_qwen_vl.md"
    blocks = [block for block in re.findall(r"```python\n(.*?)```", path.read_text(), re.DOTALL)
              if 'visual = ' in block and 'compressed = ' in block]
    assert len(blocks) == 1
    scope = {}
    exec(compile(blocks[0], str(path), "exec"), scope)
    return scope


def test_projection_preserves_count_pooling_changes_count(tensors):
    assert tensors["visual"].shape == (8, 4)
    assert tensors["projected"].shape == (8, 6)
    assert tensors["compressed"].shape == (4, 6)
    np.testing.assert_allclose(tensors["compressed"],
        (tensors["projected"][::2] + tensors["projected"][1::2]) / 2)


def test_pooling_loses_within_group_order(tensors):
    z = tensors["projected"]
    swapped = z.reshape(4, 2, 6)[:, ::-1, :]
    np.testing.assert_allclose(swapped.mean(axis=1), tensors["compressed"])
    assert not np.allclose(swapped[0, 0], z[0])
    assert z.reshape(2, 4, 6).mean(axis=1).shape == (2, 6)


def test_budget_figure_has_one_primary_location():
    architecture = (ROOT / "02_qwen_vl.md").read_text()
    geometry = (ROOT / "03_high_resolution.md").read_text()
    alignment = (ROOT / "01_vision_language.md").read_text()
    assert "/assets/ch07_qwen_vl_analysis.png" not in architecture
    assert "/assets/ch07_qwen_vl_analysis.png" in geometry
    assert "03_high_resolution.md" in architecture
    assert "02_qwen_vl.md" in alignment
    assert "没有图像编码或模型训练" in architecture
    assert "不代表某个真实模型的压缩模块" in architecture
