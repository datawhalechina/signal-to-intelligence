"""Keep concept relationships explicit and arrowheads outside node backgrounds."""

from pathlib import Path
import re
from xml.etree import ElementTree

import pytest


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DIAGRAMS = DOCS / "public/diagrams"
NS = "{http://www.w3.org/2000/svg}"
CASES = (
    ("tutorial-concept-connections.svg", "00_introduction/03_overview.md", 8),
    ("ch07-alignment-correspondences.svg", "07_multimodal_llm/02_signal_language_alignment.md", 6),
    ("ch05-llm-prediction-generation.svg", "05_llm_basics/README.md", 9),
    ("ch07-text-to-multimodal.svg", "07_multimodal_llm/README.md", 6),
    ("ch07-visual-language-interface.svg", "07_multimodal_llm/02_qwen_vl.md", 4),
)


@pytest.mark.parametrize("filename,document,count", CASES)
def test_relations_have_labels_and_visible_external_arrowheads(filename, document, count):
    svg = ElementTree.parse(DIAGRAMS / filename).getroot()
    paths = [p for p in svg.findall(f"{NS}path")
             if p.attrib.get("class") in ("arrow", "analogy", "update")]
    heads = svg.findall(f"{NS}polygon")
    labels = [t for t in svg.findall(f"{NS}text") if t.attrib.get("class") == "edge-label"]
    assert len(paths) == len(heads) == len(labels) == count
    assert all(label.text and label.text.strip() for label in labels)
    # These diagrams intentionally use absolute coordinates, without group transforms.
    assert not svg.findall(f".//*[@transform]")
    cards = svg.findall(f"{NS}rect")[1:]
    for head in heads:
        vertices = [tuple(map(float, point.split(","))) for point in head.attrib["points"].split()]
        for card in cards:
            x, y, width, height = (float(card.attrib[k]) for k in ("x", "y", "width", "height"))
            assert not any(x < px < x + width and y < py < y + height for px, py in vertices)
    content = (DOCS / document).read_text()
    assert f"/diagrams/{filename}" in content
    assert 'class="concept-diagram" tabindex="0" role="region"' in content
    image_path = (f"../public/diagrams/{filename}" if filename.startswith(("ch05-", "ch07-"))
                  else f"/diagrams/{filename}")
    assert f"[打开 SVG 原图]({image_path})" in content


def test_alignment_image_resolves_from_markdown_source():
    source = DOCS / '07_multimodal_llm/02_signal_language_alignment.md'
    content = source.read_text()
    references = re.findall(r'\]\(([^)\s]*ch07-alignment-correspondences\.svg)\)', content)
    assert len(references) == 2
    for reference in references:
        assert not reference.startswith('/')
        assert (source.parent / reference).resolve() == DIAGRAMS / 'ch07-alignment-correspondences.svg'
        assert (source.parent / reference).is_file()
    config = (DOCS / '.vitepress/config.mts').read_text()
    assert "href.replace(/^(?:\\.\\.\\/)+public\\//, '/')" in config


def test_all_ch07_images_resolve_from_source_without_chinese_filenames():
    count = 0
    for source in (DOCS / '07_multimodal_llm').rglob('*.md'):
        for reference in re.findall(r'!\[[^\]]*\]\(([^)]+)\)', source.read_text()):
            assert not reference.startswith('/'), (source, reference)
            assert not re.search(r'[\u4e00-\u9fff]', reference)
            target = (source.parent / reference).resolve()
            assert target.is_relative_to((DOCS / 'public').resolve())
            assert target.is_file(), (source, reference)
            count += 1
    assert count == 23  # Includes two LLM-to-multimodal interface diagrams.


def test_alignment_types_are_distinct_and_figures_keep_reading_order():
    svg = ElementTree.parse(DIAGRAMS / "ch07-alignment-correspondences.svg").getroot()
    text = " ".join(svg.itertext())
    for phrase in ("时间同步", "空间配准", "语义对齐", "时间残差", "几何残差", "未参与训练的配对"):
        assert phrase in text
    section = (DOCS / "07_multimodal_llm/02_signal_language_alignment.md").read_text()
    assert "不是必须依次完成的三个阶段" in section
    assert "05_rl_alignment.md" in section
    assert [int(n) for n in re.findall(r"\*图 7\.2-(\d+)：", section)] == [1, 2, 3, 4, 5, 6]


def test_overview_distinguishes_analogy_and_generation_separates_parameter_updates():
    overview = ElementTree.parse(DIAGRAMS / CASES[0][0]).getroot()
    assert all(p.attrib.get("class") == "analogy" for p in overview.findall(f"{NS}path"))
    assert "不是等价、数据流或算法替代" in " ".join(overview.itertext())
    generation = ElementTree.parse(DIAGRAMS / CASES[2][0]).getroot()
    text = " ".join(generation.itertext())
    for phrase in ("真实后继", "交叉熵损失", "参数固定", "贪心选择或按分布采样", "FFN"):
        assert phrase in text
    assert len([p for p in generation.findall(f"{NS}path") if p.attrib.get("class") == "update"]) == 1


def test_scrollable_figures_override_viewport_height_cap_only_in_scoped_container():
    css = (DOCS / ".vitepress/theme/custom.css").read_text()
    container = re.search(r"\.vp-doc \.concept-diagram\s*\{([^}]+)\}", css).group(1)
    image = re.search(r"\.vp-doc \.concept-diagram img\s*\{([^}]+)\}", css).group(1)
    assert "overflow-x: auto" in container
    assert "max-height: none" in image
    assert "min-width: 900px" in image


def test_overview_map_reflects_verified_transfer_examples_without_new_edges():
    root = ElementTree.parse(DIAGRAMS / 'tutorial-concept-connections.svg').getroot()
    text = ' '.join(root.itertext())
    for phrase in ('卷积、相关与状态递推', '观测可靠性与缺失处理',
                   '残差更新与参数先验', '概率评分与生成检查', '缩放、patch 与音频帧'):
        assert phrase in text
    assert len(root.findall(f'{NS}polygon')) == 8
