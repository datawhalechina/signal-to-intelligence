"""Keep the public maintenance entry and its old anchors without internal pages."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
APPENDIX = ROOT / "docs/appendix"


def test_retired_internal_pages_are_not_site_sources():
    for name in ("E_construction_history.md", "F_visual_guide.md", "topic_review_inventory.md"):
        assert not (APPENDIX / name).exists(), name


def test_public_maintenance_links_to_current_reports():
    home = (APPENDIX / "README.md").read_text(encoding="utf-8")
    rules = (APPENDIX / "E_project_maintenance.md").read_text(encoding="utf-8")
    assert "](E_project_maintenance.md)" in home
    for fragment in ("建设记录入口", "多模态增强与遗留任务拆分"):
        assert f'id="{fragment}"' in rules
    results = rules.split('id="多模态增强与遗留任务拆分"', 1)[1]
    assert "](../../projects/README.md#按任务选择项目)" in results


def test_maintenance_commands_have_make_targets():
    rules = (APPENDIX / "E_project_maintenance.md").read_text(encoding="utf-8")
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    commands = set(re.findall(r"\bmake (test(?:-[a-z]+)?)\b", rules))
    assert {"test", "test-core", "test-examples", "test-projects", "test-docs"} <= commands
    for command in commands:
        assert re.search(rf"(?m)^{command}:", makefile), command
