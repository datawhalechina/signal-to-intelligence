"""Learner deliverables and concepts must agree across entry points."""
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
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
    assert '条件概率的几何平均' in page
    first, second = np.array([.9, .1]), np.array([.4, .4])
    assert first.mean() > second.mean()
    assert np.exp(-np.log(first).mean()) > np.exp(-np.log(second).mean())
    assert np.isclose(np.exp(-np.log(second).mean()), 2.5)


def test_project_and_engineering_entrypoints_accept_project_and_replay_routes():
    projects = (ROOT / 'projects/README.md').read_text()
    assert '基础流程可以承担章节最低实践' in projects
    assert '“最低实践任务”之上的完整项目' not in projects
    home = (DOCS / '08_llm_engineering/README.md').read_text()
    assert '| 已保存的图像／生成记录 |' in home
    assert '回放保存记录时' in home and '练习值' in home


def test_route_figures_include_project_basics_and_saved_configuration_comparison():
    ns = {'svg': 'http://www.w3.org/2000/svg'}
    detailed = ET.parse(DOCS / 'public/diagrams/tutorial-reading-practice.svg').getroot()
    stages = detailed.findall('svg:g', ns)
    assert 'projects/ 基础流程' in ''.join(stages[1].itertext())
    assert '比较已有配置' in ''.join(stages[2].itertext())
    simple = ET.parse(DOCS / 'public/diagrams/readme-practice-path.svg').getroot()
    text = ''.join(simple.itertext())
    assert 'code/ 或 projects/' in text and '复算记录' in text
    guide = (DOCS / '00_introduction/05_how_to_use_this_tutorial.md').read_text()
    assert '完成参数修改与结果解释后进入项目' not in guide


def test_agent_and_navigation_prose_match_actual_implementation():
    agent = (DOCS / '06_llm_applications/04_agent.md').read_text()
    assert '确定性规则' in agent and '模型在运行时决定工具' in agent
    assert '只有当下一步工具和参数需要根据中间结果动态选择时' not in agent
    pretrain = (DOCS / '05_llm_basics/01_pretraining.md').read_text()
    assert '以及 GPT 系列的训练路线案例' not in pretrain
    architecture = (DOCS / '04_transformer/04_architecture.md').read_text()
    assert '最重要的桥接点之一' not in architecture
