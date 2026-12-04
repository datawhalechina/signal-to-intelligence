"""Keep application synthesis concrete and cross-chapter explanations single-owned."""

from pathlib import Path
import re
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SYSTEM = DOCS / "06_llm_applications/05_system_design.md"
LEGACY_SYSTEM_ANCHORS = (
    "prompt、微调、rag-和-agent-分别改变什么", "技术路线选择", "决策树", "常用方法对比",
    "三种架构模式", "模式一-简单问答", "模式二-rag-问答", "模式三-agent-工作流",
    "实战案例", "案例1-企业客服机器人", "案例2-代码生成助手", "案例3-数据分析助手",
    "把模型与部署需求交给工程评估", "决策检查清单", "示例-用假设配置比较应用路线与成本",
)


def test_retrieval_example_runs_with_fixed_text_and_candidate_order(capsys):
    blocks = re.findall(r"```python\n(.*?)```", SYSTEM.read_text(), re.DOTALL)
    assert len(blocks) == 1
    scope = {}
    exec(compile(blocks[0], str(SYSTEM), "exec"), scope)
    output = capsys.readouterr().out
    assert "coarse_without_shape" in output and "correct rank: 3" in output
    assert "full_attributes" in output and "correct rank: 1" in output
    assert scope["query"] == "a blue triangle on a dark background"
    assert scope["result"]["config"]["image_count"] == 18


def test_system_synthesis_keeps_old_anchors_and_points_to_primary_explanations():
    text = SYSTEM.read_text()
    for anchor in LEGACY_SYSTEM_ANCHORS:
        assert f'<a id="{anchor}"></a>' in text
    assert "### 案例：按描述找图，哪些步骤需要模型或工具" in text
    assert "## 本节小结" in text
    for path in ("01_prompt_engineering.md", "02_finetuning.md", "03_rag.md", "04_agent.md",
                 "../05_llm_basics/03_model_families.md", "../08_llm_engineering/04_evaluation_benchmark.md"):
        assert path in text
    assert "ch06_system_design.png" not in text  # invented radar scores no longer appear as task evidence
    assert "system_design_demo.py" in text  # optional historical code remains available
    assert "| 可解释性 | 中 | 高" not in text
    assert "下一步随返回结果改变" in text
    css = (DOCS / ".vitepress/theme/custom.css").read_text()
    assert ".vp-doc :is(h2, h3, h4, a[id])" in css


def test_new_workflow_diagram_connects_ranking_to_separate_evaluation():
    namespace = "{http://www.w3.org/2000/svg}"
    svg = ElementTree.parse(DOCS / "public/diagrams/ch06-workflow-evidence-handoff.svg").getroot()
    assert svg.attrib["role"] == "img"
    assert svg.find(f"{namespace}desc") is not None
    text = " ".join(svg.itertext())
    assert "已知正例只用于离线评价" in text
    assert "不调用 LLM" in text
    heads, paths = svg.findall(f"{namespace}polygon"), svg.findall(f"{namespace}path")
    labels = [node for node in svg.findall(f"{namespace}text") if node.attrib.get("class") == "edge-label"]
    assert len(heads) == len(paths) == len(labels) == 5
    cards = svg.findall(f"{namespace}rect")[1:]
    for head in heads:
        for point in head.attrib["points"].split():
            px, py = map(float, point.split(","))
            for card in cards:
                x, y, width, height = [float(card.attrib[k]) for k in ("x", "y", "width", "height")]
                assert not (x < px < x+width and y < py < y+height)
    source = SYSTEM.read_text()
    assert 'class="concept-diagram" tabindex="0" role="region"' in source
    assert "[打开 SVG 原图](../public/diagrams/ch06-workflow-evidence-handoff.svg)" in source


def test_transfer_fields_have_one_home_and_real_wording_evidence_stays_in_cases():
    cases = (DOCS / "07_multimodal_llm/05_case_studies.md").read_text()
    topic = (DOCS / "07_multimodal_llm/extensions/multimodal_applications_advanced.md").read_text()
    transfer = cases.split("## 将错误分析迁移到文档、图表和多语言", 1)[1].split("## 本节小结", 1)[0]
    assert "| 文档字段提取 |" not in transfer
    assert "#文档、图表与多语言任务的迁移练习" in transfer
    assert "| 文档字段提取 |" in topic
    assert "原文转写、任务结果、输入与输出语言" in topic
    assert "REAL_ENCODER_COMPARISON.md" in cases and "0.1502" in cases


def test_cost_policies_use_fixed_quality_checks_and_count_failed_calls():
    text = (DOCS / "08_llm_engineering/03_cost_optimization.md").read_text()
    assert "简单任务 → 小模型" not in text
    assert "Agent 切 RAG" not in text
    assert "区间内总成本 / 通过任务检查的输出数" in text
    assert "失败调用、重试、缓存与存储" in text
    assert "没有合格输出时，该比值无法计算" in text
    assert "模型版本、Prompt 版本、权限范围和知识库版本" in text
    assert "完整回答缓存命中率为 0 与 0.5" in text
