"""Execute coordinate handoff checks without OCR, models or device actions."""
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOPIC = ROOT / "docs/07_multimodal_llm/extensions/multimodal_applications_advanced.md"


@pytest.fixture
def restore():
    blocks = re.findall(r"```python\n(.*?)```", TOPIC.read_text(), re.DOTALL)
    assert len(blocks) == 1
    scope = {}
    exec(compile(blocks[0], str(TOPIC), "exec"), scope)
    return scope["restore_box"]


def test_rescaling_box_and_view_preserves_original_coordinates(restore):
    box, crop = [20, 10, 60, 30], [100, 50, 500, 250]
    before_box, before_crop = box[:], crop[:]
    result = restore(box, crop, (200, 100), (800, 600))
    assert result == (140, 70, 220, 110)
    assert restore([2*x for x in box], crop, (400, 200), (800, 600)) == result
    assert restore(box, crop, (400, 200), (800, 600)) == (120, 60, 160, 80)
    assert box == before_box and crop == before_crop


def test_full_view_maps_to_crop_with_nonuniform_scaling(restore):
    assert restore((0, 0, 100, 100), (20, 30, 420, 230),
                   (100, 100), (800, 600)) == (20, 30, 420, 230)


@pytest.mark.parametrize("box,crop,view,image", [
    ((0, 0, 1, 1), (0, 0, 10, 10), (0, 10), (10, 10)),
    ((0, 0, 1, 1), (0, 0, 10, 10), (10, 10), (-1, 10)),
    ((0, 0, 1, 1), (-1, 0, 10, 10), (10, 10), (10, 10)),
    ((0, 0, 1, 1), (0, 0, 11, 10), (10, 10), (10, 10)),
    ((0, 0, 1, 1), (2, 0, 2, 10), (10, 10), (10, 10)),
    ((0, 0, 11, 1), (0, 0, 10, 10), (10, 10), (10, 10)),
    ((2, 0, 1, 1), (0, 0, 10, 10), (10, 10), (10, 10)),
    ((0, 0, float('nan'), 1), (0, 0, 10, 10), (10, 10), (10, 10)),
    ((0, 0, 1, 1), (0, 0, 10, 10), (float('inf'), 10), (10, 10)),
])
def test_invalid_geometry_rejected(restore, box, crop, view, image):
    with pytest.raises(ValueError):
        restore(box, crop, view, image)


def test_topic_owns_handoffs_and_preserves_links():
    text = TOPIC.read_text()
    for target in ("../03_high_resolution.md", "../../06_llm_applications/extensions/agent_advanced.md",
                   "../../08_llm_engineering/extensions/inference_deployment.md",
                   "../../../projects/image_text_retrieval/COCO_RESULTS.md"):
        assert target in text
    assert "ch07_case_studies.png" in text
    assert "不读取任务图像或产生模型预测" in text
    assert "评价的是图文检索" in text
    assert "冻结评价图库只用于最终评价" in text
    for anchor in ("扩展-多模态系统组合", "多模态-rag", "ocr-与多模态模型的组合",
                   "视觉-agent", "图像尺寸与资源控制", "零样本图像分类提示", "最小系统评测",
                   "文档、图表与多语言任务的迁移练习", "示意-整理文档、图表和多语言任务的评测流程"):
        assert f'id="{anchor}"' in text or "{#" + anchor + "}" in text
