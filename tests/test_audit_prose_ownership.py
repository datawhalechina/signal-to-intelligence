"""Keep experiment metadata and qualification details in their primary pages."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_input_quality_and_resource_pages_keep_distinct_responsibilities():
    input_page = (ROOT / 'docs/07_multimodal_llm/03_high_resolution.md').read_text()
    quality = (ROOT / 'docs/07_multimodal_llm/04_applications.md').read_text()
    resources = (ROOT / 'docs/08_llm_engineering/06_edge_multimodal_deployment.md').read_text()
    report = (ROOT / 'projects/image_text_retrieval/GENERATION_BUDGET_RESULTS.md').read_text()
    assert '04_applications.md#图像描述' in input_page
    assert 'AUTOMATIC_CAPTION_CHECKS.md' in quality
    assert '31.9ms' not in input_page and '60.6ms' not in input_page
    assert '31.9' in resources and '60.6' in resources
    assert '| `diagnostics` |' in report and '| `memory` |' in report
    assert '没有预设采用门槛' in resources


def test_estimation_headings_and_hardware_deliverables_are_specific():
    estimation = (ROOT / 'docs/01_dsp/07_signal_estimation.md').read_text()
    assert '\n### 原理\n' not in estimation
    assert '{#原理}' in estimation and '{#原理-1}' in estimation and '{#原理-2}' in estimation
    hardware = (ROOT / 'docs/08_llm_engineering/extensions/hardware_acceleration_and_conversion.md').read_text()
    assert '可选转换实践' in hardware
    assert '计划完成' in hardware and '转换验收完成' in hardware
