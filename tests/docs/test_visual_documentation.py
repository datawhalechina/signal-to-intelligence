"""Check chapter diagram placement and links to the relevant lessons."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
CORE_CHAPTERS = (
    "00_introduction", "01_dsp", "02_optimization", "03_deep_learning_fast",
    "04_transformer", "05_llm_basics", "06_llm_applications", "07_multimodal_llm",
    "08_llm_engineering",
)
DIAGRAM_PATTERN = re.compile(r"!\[[^]\n]+\]\(((?:/|\.\./public/)diagrams/[^)]+\.svg)\)")


def read(path):
    return (DOCS / path).read_text(encoding="utf-8")


def test_every_chapter_has_an_opening_svg_before_its_practice_or_catalog():
    for chapter in CORE_CHAPTERS:
        source = DOCS / chapter / "README.md"
        home = source.read_text(encoding="utf-8")
        boundary = "## 本章内容" if chapter == "00_introduction" else 'id="最低实践任务"'
        opening, after = home.split(boundary, 1)
        urls = DIAGRAM_PATTERN.findall(opening)
        assert len(urls) == 1, chapter
        url = urls[0]
        diagram = DOCS / "public" / url.lstrip("/") if url.startswith("/") else source.parent / url
        assert diagram.is_file(), (chapter, url)
        if chapter != "00_introduction":
            assert re.search(r"\]\(\.\./appendix/C_code_guide\.md#[^)]+\)", after), chapter


def test_signal_language_alignment_and_edge_acceptance_are_core_sections():
    config = read(".vitepress/config.mts")
    for chapter, stem in (
        ("07_multimodal_llm", "02_signal_language_alignment"),
        ("08_llm_engineering", "06_edge_multimodal_deployment"),
    ):
        assert f"]({stem}.md)" in read(f"{chapter}/README.md")
        assert f"link: '/{chapter}/{stem}'" in config


def test_segmentation_and_mining_lessons_embed_their_bridge_figures():
    for lesson, figure in (
        ("03_deep_learning_fast/04_image_segmentation.md", "ch03-segmentation-geometry-bridge.svg"),
        ("02_optimization/08_data_mining_patterns.md", "ch01-07-data-mining-bridge.svg"),
    ):
        assert f"../public/diagrams/{figure}" in DIAGRAM_PATTERN.findall(read(lesson))
        assert (DOCS / "public/diagrams" / figure).is_file()


def test_visual_mainline_diagram_and_chapter_links_connect_the_lessons():
    figure = "ch03-07-visual-mainline.svg"
    assert f"../public/diagrams/{figure}" in DIAGRAM_PATTERN.findall(
        read("03_deep_learning_fast/06_why_transformer_better.md")
    )
    assert (DOCS / "public/diagrams" / figure).is_file()
    for page, target in (
        ("03_deep_learning_fast/README.md", "06_why_transformer_better.md#从网格特征到视觉-token"),
        ("04_transformer/README.md", "04_architecture.md#同一注意力结构怎样处理文本与视觉-token"),
        ("07_multimodal_llm/README.md", "01_vision_language.md#分别检查图文匹配、区域定位与空间测量"),
    ):
        assert f"]({target})" in read(page)
