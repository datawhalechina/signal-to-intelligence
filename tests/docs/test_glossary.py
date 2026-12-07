"""Check glossary entries and reader-facing destinations."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
GLOSSARY_PATH = DOCS / "appendix/G_glossary.md"


def glossary_text():
    return GLOSSARY_PATH.read_text(encoding="utf-8")


def glossary_entries(glossary):
    entries = {}
    for line in glossary.splitlines():
        match = re.match(r"^\|\s*\*\*([^|]+?)\*\*\s*\|", line)
        if match:
            term = match[1]
            assert term not in entries, term
            entries[term] = line
    return entries


def test_glossary_covers_the_cross_chapter_core_vocabulary():
    entries = glossary_entries(glossary_text())
    required_terms = {
        "表示",
        "嵌入",
        "token",
        "注意力",
        "反馈",
        "奖励",
        "优势",
        "损失函数",
        "梯度",
        "参数更新",
        "时间帧 / 分析窗口",
        "窗函数",
        "上下文窗口",
        "模型推理",
        "推理能力",
        "预测",
        "生成",
        "Prompt",
        "微调",
        "检索增强生成",
        "Agent",
        "表示对齐",
        "偏好对齐",
        "融合",
        "信号 token",
        "相机内参",
        "相机外参 / 位姿",
        "PnP",
        "三角化",
        "运动恢复结构",
        "多视图立体",
        "光束法平差",
        "提示驱动分割",
        "量化",
        "端侧部署",
    }
    assert required_terms <= entries.keys(), sorted(required_terms - entries.keys())


def test_glossary_has_distinct_entries_for_overloaded_terms():
    glossary = glossary_text()
    entries = glossary_entries(glossary)
    for term, english in (
        ("统计推断", "Statistical inference"),
        ("模型推理", "Model inference"),
        ("推理能力", "Reasoning capability"),
        ("信源编码 / 译码", "Source coding / decoding"),
        ("信道编码 / 译码", "Channel coding / decoding"),
    ):
        assert english in entries[term]
    assert all(word in entries["token"] for word in ("离散", "连续"))
    assert {"编码器", "解码器", "Decode", "信号 token", "视觉 token"} <= entries.keys()
    assert "](A_math_reference.md)" in glossary
    assert "](E_project_maintenance.md#术语表维护规则)" in glossary


def test_glossary_is_linked_from_tutorial_entrypoints():
    for source, link in (
        (ROOT / "README.md", "](docs/appendix/G_glossary.md)"),
        (DOCS / "index.md", "](/appendix/G_glossary)"),
        (DOCS / "appendix/README.md", "](G_glossary.md)"),
        (DOCS / "00_introduction/03_how_to_use_this_tutorial.md", "](../appendix/G_glossary.md)"),
        (DOCS / ".vitepress/config.mts", "link: '/appendix/G_glossary'"),
    ):
        assert link in source.read_text(encoding="utf-8"), source


def test_alignment_terms_link_to_their_comparison_in_chapter_seven():
    entries = glossary_entries(glossary_text())
    target = "../07_multimodal_llm/02_signal_language_alignment.md#时间同步、空间配准与语义对齐分别对应什么"
    for term in ("时间同步", "空间配准", "语义对齐"):
        assert f"]({target})" in entries[term]
