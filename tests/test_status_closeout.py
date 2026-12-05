"""Current experiment state is distinct from historical protocols and quality claims."""
from pathlib import Path
import json
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_current_project_status_does_not_requeue_completed_budget():
    text = (ROOT/"projects/image_text_retrieval/README.md").read_text()
    assert "三档预算待验证" not in text
    assert "判断字段保持为空" not in text
    assert "reviewer_01 引导式人工观察" in text
    assert "不能称为独立盲评" in text


def test_topic_inventory_separates_completed_budget_from_quality_acceptance():
    text = (ROOT / 'docs/appendix/topic_review_inventory.md').read_text()
    assert 'GENERATION_BUDGET_RESULTS.md' in text
    assert '任务质量门槛和采用判断尚未完成' in text
    assert '生成模型语言接口预算、GRPO／Agentic RL 训练' not in text


def test_quality_protocol_replay_commands_produce_mechanical_signals(tmp_path):
    page = ROOT / 'projects/image_text_retrieval/CAPTION_QUALITY.md'
    blocks = re.findall(r'```bash\n(.*?)```', page.read_text(), re.DOTALL)
    commands = blocks[0].replace('\\\n', '').strip().splitlines()
    output = tmp_path / 'quality_checks'
    for command in commands:
        args = shlex.split(command)
        assert args[0] == 'python'
        args[0] = sys.executable
        if '--output-dir' in args:
            args[args.index('--output-dir') + 1] = str(output)
        subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=True)
    report = json.loads((output / 'report.json').read_text())
    assert [item['cap_count'] for item in report['conditions']] == [4, 6, 6]
    assert report['factual_review_status'] == 'not_reviewed'
    assert 'clip' not in report


def test_quality_protocol_is_linked_without_claiming_new_scores():
    project = ROOT / 'projects/image_text_retrieval'
    for filename in ('README.md', 'AUTOMATIC_CAPTION_CHECKS.md', 'GENERATION_BUDGET_RESULTS.md'):
        assert '(CAPTION_QUALITY.md)' in (project / filename).read_text()
    text = (project / 'CAPTION_QUALITY.md').read_text()
    assert '参考指标、对象解析和新划分尚未实现' in text
    assert '标注 SHA-256' in text
    assert '不直接算幻觉' in text
    assert '不能事后补填并声称通过' in text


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
    assert "04_applications.md#图像描述" in chapter7
    assert "名义1024为何不一定是1024个位置" in chapter7
    assert "不能写成TTFT" in chapter8
    assert "不增加GPU运行要求" in chapter8


def test_real_generation_entrypoints_do_not_promise_notebook_coverage():
    guide = (ROOT/"docs/appendix/C_code_guide.md").read_text()
    notebooks = (ROOT/"notebooks/README.md").read_text()
    assert "Python3.12.16、PyTorch2.8.0+cu128、Transformers4.57.1" in guide
    assert "尚未加入Notebook" in guide
    assert "未加入交互Notebook" in notebooks
