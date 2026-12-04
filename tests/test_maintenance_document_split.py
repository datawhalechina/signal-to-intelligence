"""Long-lived editing rules and historical implementation evidence have separate homes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPENDIX = ROOT / "docs/appendix"


def test_rules_and_historical_batches_are_separate_and_linked():
    rules = (APPENDIX / "E_project_maintenance.md").read_text(encoding="utf-8")
    history = (APPENDIX / "E_construction_history.md").read_text(encoding="utf-8")
    for title in ("单一源头原则", "图片资产同步", "测试维护规则", "Notebook 维护规则",
                  "术语表维护规则", "各章专题职责", "维护原则"):
        assert f"# {title}" in rules
    for marker in ("| X0 |", "| D01 |", "| R01 |", "| P2-F4 |", "| C2-6（已完成） |"):
        assert marker in history
        assert marker not in rules
    assert "E_construction_history.md#多模态增强与遗留任务拆分" in rules
    assert '<span id="多模态增强与遗留任务拆分"></span>' in rules
    assert "E_project_maintenance.md" in history
    assert "历史条目保留当时的任务与未测范围，不代表当前待办" in history
    assert "## 近期验收记录" in history


def test_appendix_navigation_exposes_history_without_replacing_rules():
    for filename in ("README.md", "INDEX.md"):
        text = (APPENDIX / filename).read_text(encoding="utf-8")
        assert "E_construction_history.md" in text
        assert "E_project_maintenance.md" in text
    projects = (ROOT / "projects/README.md").read_text(encoding="utf-8")
    assert "E_construction_history.md#多模态增强与遗留任务拆分" in projects
