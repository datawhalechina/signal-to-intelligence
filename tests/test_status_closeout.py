"""Current experiment state is distinct from historical protocols and quality claims."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_current_project_status_does_not_requeue_completed_budget():
    text = (ROOT/"projects/image_text_retrieval/README.md").read_text()
    assert "三档预算待验证" not in text
    assert "判断字段保持为空" not in text
    assert "reviewer_01 引导式人工观察" in text
    assert "不能称为独立盲评" in text


def test_maintenance_separates_cpu_history_gpu_evidence_and_optional_human_checks():
    text = (ROOT/"docs/appendix/E_construction_history.md").read_text()
    assert "后续Qwen GPU预算见F4" in text
    assert "自动信号优先、人工可选抽查" in text
    assert "当前收口顺序" in text
    assert "历史CLIP预算环境" in text


def test_budget_cases_split_input_semantics_and_resource_accounting():
    chapter7 = (ROOT/"docs/07_multimodal_llm/03_high_resolution.md").read_text()
    chapter8 = (ROOT/"docs/08_llm_engineering/06_edge_multimodal_deployment.md").read_text()
    assert "{#generation-budget-case}" in chapter7
    assert "{#generation-budget-resources}" in chapter8
    assert "人工仅按疑点可选抽查" in chapter7
    assert "名义1024为何不一定是1024个位置" in chapter7
    assert "不能写成TTFT" in chapter8
    assert "不增加GPU运行要求" in chapter8


def test_real_generation_entrypoints_do_not_promise_notebook_coverage():
    guide = (ROOT/"docs/appendix/C_code_guide.md").read_text()
    notebooks = (ROOT/"notebooks/README.md").read_text()
    assert "Python3.12.16、PyTorch2.8.0+cu128、Transformers4.57.1" in guide
    assert "尚未加入Notebook" in guide
    assert "未加入交互Notebook" in notebooks
