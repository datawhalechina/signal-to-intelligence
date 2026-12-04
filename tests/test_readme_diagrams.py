"""README summaries work without the documentation site's scrolling styles."""

from pathlib import Path
import re
from xml.etree import ElementTree

import pytest


ROOT = Path(__file__).resolve().parents[1]
DIAGRAMS = ROOT / "docs/public/diagrams"
NS = "{http://www.w3.org/2000/svg}"
SUMMARIES = ("readme-thought-transfer.svg", "readme-practice-path.svg")


@pytest.mark.parametrize("filename", SUMMARIES)
def test_readme_summaries_are_compact_and_have_external_arrowheads(filename):
    svg = ElementTree.parse(DIAGRAMS / filename).getroot()
    assert float(svg.attrib["viewBox"].split()[2]) == 640
    assert svg.attrib["role"] == "img"
    assert svg.find(f"{NS}title").text
    assert svg.find(f"{NS}desc").text
    assert not svg.findall(f".//*[@transform]")
    assert len(svg.findall(f"{NS}polygon")) == (3 if filename == SUMMARIES[0] else 4)
    cards = svg.findall(f"{NS}rect")[1:]
    for head in svg.findall(f"{NS}polygon"):
        vertices = [tuple(map(float, point.split(","))) for point in head.attrib["points"].split()]
        for card in cards:
            x, y, width, height = (float(card.attrib[k]) for k in ("x", "y", "width", "height"))
            assert not any(x < px < x + width and y < py < y + height for px, py in vertices)


def test_transfer_is_analogy_and_practice_expresses_alternatives():
    transfer = ElementTree.parse(DIAGRAMS / SUMMARIES[0]).getroot()
    text = " ".join(transfer.itertext())
    for phrase in ("思想对照", "时空同步与配准", "内容配对", "预测分布"):
        assert phrase in text
    assert all(p.attrib.get("class") == "analogy" for p in transfer.findall(f"{NS}path"))
    practice = ElementTree.parse(DIAGRAMS / SUMMARIES[1]).getroot()
    text = " ".join(practice.itertext())
    for phrase in ("二选一", "code/", "notebooks/", "最低实践", "按需选择"):
        assert phrase in text
    assert all(p.attrib.get("class") == "flow" for p in practice.findall(f"{NS}path"))


def test_readme_positions_and_headings_stay_flat():
    content = (ROOT / "README.md").read_text()
    assert content.index("## 本地运行") < content.index("## 学习主线") < content.index(SUMMARIES[0])
    assert SUMMARIES[1] not in content
    guide = (ROOT / "docs/00_introduction/05_how_to_use_this_tutorial.md").read_text()
    assert SUMMARIES[1] in guide and "实际覆盖" in guide
    assert re.findall(r"^## (.+)$", content, re.MULTILINE) == [
        "如何开始", "本地运行", "学习主线", "章节导航", "项目实践", "仓库结构与贡献", "LICENSE"]
    for filename in SUMMARIES[:1]:
        assert re.search(r'<img src="docs/public/diagrams/' + re.escape(filename) +
                         r'" alt="[^"]+" width="640">', content)
    assert 'class="concept-diagram"' not in content
    assert "tutorial-roadmap.svg" in content
    assert "tutorial-roadmap-mobile.svg" in content
    assert "03_overview.md#四条跨章节连接" in content
    assert "05_how_to_use_this_tutorial.md#按什么顺序阅读和实践" in content


def test_entrypoints_keep_first_run_early_and_project_status_in_reports():
    readme = (ROOT / "README.md").read_text()
    site = (ROOT / "docs/index.md").read_text()
    assert site.index("## 运行第一个实验") < site.index("## 学习主线") < site.index("## 章节目录")
    assert readme.count('<img src="docs/public/diagrams/') == 2
    for text in (readme, site):
        assert "projects/image_text_retrieval/README.md" in text
        assert "projects/prompt_comparison/README.md" in text
        assert "同一实验已有 Notebook" in text
        assert "可选练习" in text
        assert "结果及验证范围" in text


def test_version_and_entry_details_do_not_create_extra_information_levels():
    text = (ROOT / "README.md").read_text()
    assert re.search(r"^\*\*版本：\*\* [^\n]+\n\n---", text, re.MULTILINE)
    assert "特征训练" not in text
    assert "选择综合项目" not in text
    assert "build_synthetic_sequence" not in text
    chapter = (ROOT / "docs/04_transformer/README.md").read_text()
    assert "build_synthetic_sequence" in chapter
    assert "x[0, 0, 1] += 1.0" in chapter
