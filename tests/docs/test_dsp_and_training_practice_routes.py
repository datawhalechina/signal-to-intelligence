"""Check the DSP and regression practice diagrams and documented commands."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
DSP_TOPICS = ROOT / "docs/01_dsp/extensions"


def test_dsp_topic_image_source_and_formula_layout():
    stochastic = (DSP_TOPICS / 'stochastic_processes.md').read_text(encoding='utf-8')
    assert '../../../assets/ch01_stochastic_processes.png' in stochastic
    assert 'public/assets/ch01_stochastic_processes.png' not in stochastic
    assert stochastic.count(r'\begin{aligned}') == 3
    assert (DSP_TOPICS / 'linear_systems.md').read_text(encoding='utf-8').count(r'\begin{aligned}') == 2


def test_documented_training_workflow_commands_choose_both_output_paths():
    text = (ROOT / "docs/02_optimization/01_gradient_descent.md").read_text(encoding="utf-8")
    commands = re.findall(r"```bash\n(python [^\n]*linear_logistic_regression\.py --workflow\b.*?)\n```", text, re.DOTALL)
    assert len(commands) == 2
    for command in commands:
        report = re.search(r"--report-path (\S+)", command)
        figure = re.search(r"--figure-path (\S+)", command)
        assert report and figure
        assert Path(report.group(1)).parent == Path(figure.group(1)).parent


def test_walkthrough_has_matching_practice_code_and_diagrams():
    section = (ROOT / "docs/02_optimization/01_gradient_descent.md").read_text()
    readme = (ROOT / "docs/02_optimization/README.md").read_text()
    assert "linear_logistic_regression.py --workflow" in section
    assert "](01_gradient_descent.md#实验-用验证误差选学习率-再评价测试结果)" in readme
    assert "--workflow" not in readme
    assert "ch02-training-workflow.svg" in section
    assert "ch02_training_workflow.png" in section
    assert "mmse_vs_nn.py" not in section
    assert "python code/ch02_optimization/linear_logistic_regression.py --workflow" in (
        ROOT / "Makefile"
    ).read_text()
