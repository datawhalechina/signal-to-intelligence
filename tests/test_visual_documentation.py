"""Guardrails for chapter-level SVG diagrams and their documentation links."""

import re
from pathlib import Path
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CORE_CHAPTERS = (
    "00_introduction",
    "01_dsp",
    "02_optimization",
    "03_deep_learning_fast",
    "04_transformer",
    "05_llm_basics",
    "06_llm_applications",
    "07_multimodal_llm",
    "08_llm_engineering",
)
LEARNING_LOOP_CHAPTERS = CORE_CHAPTERS[1:]
DIAGRAM_PATTERN = re.compile(r"!\[[^]]*\]\(((?:/|\.\./public/)diagrams/[^)]+\.svg)\)")
SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"
DIAGRAM_DIR = DOCS / "public" / "diagrams"


def chapter_diagrams():
    """Return chapter README paths and their declared SVG diagram paths."""
    diagrams = []
    for chapter in CORE_CHAPTERS:
        readme_path = DOCS / chapter / "README.md"
        content = readme_path.read_text(encoding="utf-8")
        assert "*章节主图：" in content, f"{chapter} must explain its chapter diagram"
        matches = DIAGRAM_PATTERN.findall(content)
        assert matches, f"{chapter} must reference a chapter SVG diagram"
        for diagram_url in matches:
            diagram_path = (DOCS / "public" / diagram_url.removeprefix("/")
                            if diagram_url.startswith('/') else readme_path.parent / diagram_url)
            assert diagram_path.is_file(), f"Missing diagram: {diagram_url}"
        primary = DIAGRAM_PATTERN.findall(content.split("\n## ", 1)[0])
        assert len(primary) == 1, f"{chapter} must have one opening main diagram"
        diagrams.extend(primary)
    return diagrams


def test_every_core_chapter_has_a_maintained_svg_main_diagram():
    diagram_paths = chapter_diagrams()

    assert len(diagram_paths) == len(CORE_CHAPTERS)


def test_all_maintained_svg_diagrams_are_accessible_and_scalable():
    diagram_paths = sorted(DIAGRAM_DIR.glob("*.svg"))

    assert diagram_paths
    for diagram_path in diagram_paths:

        root = ElementTree.parse(diagram_path).getroot()
        assert root.tag == f"{SVG_NAMESPACE}svg"
        assert root.attrib.get("role") == "img"
        assert root.attrib.get("viewBox")
        assert root.find(f"{SVG_NAMESPACE}title") is not None
        assert root.find(f"{SVG_NAMESPACE}desc") is not None


def test_tutorial_roadmap_uses_explicit_visible_arrowheads():
    """Keep the snake-shaped chapter order readable across SVG renderers."""
    for filename in ("tutorial-roadmap.svg", "tutorial-roadmap-mobile.svg"):
        root = ElementTree.parse(DIAGRAM_DIR / filename).getroot()
        arrow_paths = root.findall(f".//{SVG_NAMESPACE}path[@class='arrow']")
        arrowheads = root.findall(
            f".//{SVG_NAMESPACE}polygon[@class='arrowhead']"
        )
        feedback_heads = root.findall(
            f".//{SVG_NAMESPACE}polygon[@class='feedback-head']"
        )

        assert len(arrow_paths) == 7, filename
        assert len(arrowheads) == 7, filename
        assert len(feedback_heads) == 1, filename


def test_chapters_one_to_eight_connect_diagram_practice_and_code():
    for chapter in LEARNING_LOOP_CHAPTERS:
        content = (DOCS / chapter / "README.md").read_text(encoding="utf-8")

        assert "## 小节目录" in content
        assert "## 最低实践任务" in content
        assert "## 代码实验" in content
        assert "## 专题阅读" in content
        assert len(re.findall(r"^## ", content, re.MULTILINE)) == 4


def test_signal_language_alignment_and_edge_acceptance_are_core_sections():
    chapter_seven = (DOCS / "07_multimodal_llm/README.md").read_text(encoding="utf-8")
    chapter_eight = (DOCS / "08_llm_engineering/README.md").read_text(encoding="utf-8")
    vitepress_config = (DOCS / ".vitepress/config.mts").read_text(encoding="utf-8")

    assert "02_signal_language_alignment.md" in chapter_seven
    assert "06_edge_multimodal_deployment.md" in chapter_eight
    assert "/07_multimodal_llm/02_signal_language_alignment" in vitepress_config
    assert "/08_llm_engineering/06_edge_multimodal_deployment" in vitepress_config


def test_segmentation_geometry_bridge_is_accessible_and_explained():
    section = (DOCS / "03_deep_learning_fast/04_image_segmentation.md").read_text(
        encoding="utf-8"
    )
    diagram = DIAGRAM_DIR / "ch03-segmentation-geometry-bridge.svg"

    assert "/diagrams/ch03-segmentation-geometry-bridge.svg" in section
    assert "二维掩码不能替代深度与位姿" in section
    assert diagram.is_file()


def test_visual_mainline_connects_signal_geometry_tokens_and_alignment():
    chapter_three = (DOCS / "03_deep_learning_fast/README.md").read_text(
        encoding="utf-8"
    )
    transformer_bridge = (
        DOCS / "03_deep_learning_fast/06_why_transformer_better.md"
    ).read_text(encoding="utf-8")
    chapter_four = (DOCS / "04_transformer/README.md").read_text(encoding="utf-8")
    chapter_seven = (DOCS / "07_multimodal_llm/README.md").read_text(
        encoding="utf-8"
    )
    diagram = DIAGRAM_DIR / "ch03-07-visual-mainline.svg"

    assert "06_why_transformer_better.md#从网格特征到视觉-token" in chapter_three
    assert "## 从网格特征到视觉 token" in transformer_bridge
    assert "/diagrams/ch03-07-visual-mainline.svg" in transformer_bridge
    assert "04_architecture.md#同一注意力结构怎样处理文本与视觉-token" in chapter_four
    architecture = (DOCS / "04_transformer/04_architecture.md").read_text(encoding="utf-8")
    assert "## 同一注意力结构怎样处理文本与视觉 token" in architecture
    assert "01_vision_language.md#分别检查图文匹配、区域定位与空间测量" in chapter_seven
    vision_section = (DOCS / "07_multimodal_llm/01_vision_language.md").read_text(encoding="utf-8")
    assert "深度误差、位姿误差、重投影误差" in vision_section
    assert "按任务组合视觉编码器、检测、分割或几何模块" in vision_section
    assert diagram.is_file()


def test_data_mining_bridge_connects_fixed_and_learned_representations():
    section = (DOCS / "02_optimization/08_data_mining_patterns.md").read_text(
        encoding="utf-8"
    )
    diagram = DIAGRAM_DIR / "ch01-07-data-mining-bridge.svg"

    assert "/diagrams/ch01-07-data-mining-bridge.svg" in section
    assert "聚类用于分析数据结构" in section
    assert "检索与跨模态匹配则直接按候选相关性排序，具体步骤由任务选择" in section
    assert diagram.is_file()
