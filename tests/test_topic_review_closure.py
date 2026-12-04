"""Guard entry-point consistency after the scoped extensions review."""
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


@pytest.mark.parametrize("path", [
    "07_multimodal_llm/README.md", "appendix/C_code_guide.md",
])
def test_real_retrieval_status_links_to_evidence(path):
    text = (DOCS / path).read_text()
    assert "COCO_RESULTS.md" in text
    assert "真实权重结果待验证" not in text
    assert "真实权重实测待验证" not in text


@pytest.mark.parametrize("chapter", ["01_dsp", "02_optimization", "03_deep_learning_fast",
    "04_transformer", "05_llm_basics", "06_llm_applications", "07_multimodal_llm", "08_llm_engineering"])
def test_minimum_practice_does_not_require_extensions(chapter):
    home = (DOCS / chapter / "README.md").read_text()
    sections = re.split(r"(?m)^## ", home)
    minimum = next(s for s in sections if s.startswith("最低实践任务"))
    assert "](extensions/" not in minimum
    assert "```" in minimum or "| 路线 |" in minimum


def test_navigation_uses_topics_actual_questions():
    navigation = (DOCS / ".vitepress/config.mts").read_text()
    for label in ("5.E1 PPO、DPO 与 GRPO 目标", "5.E2 评估样本与评分复核",
                  "5.E3 参数高效微调方法", "5.E5 预测、压缩与配对概率"):
        assert label in navigation
    for old in ("5.E1 对齐详解", "5.E2 评估调查", "5.E3 微调调查"):
        assert old not in navigation
