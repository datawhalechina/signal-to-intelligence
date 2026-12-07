"""Check navigation shared by chapter homes, sidebars and project indexes."""

from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
PROJECTS = ROOT / "projects"
CHAPTERS = sorted(path.parent.name for path in DOCS.glob("0[1-8]*/README.md"))
ENGINEERING = DOCS / "08_llm_engineering"
ENGINEERING_NUMBER = re.compile(r"^8\.(\d+)(?=\s|[：:]|$)")
MARKDOWN_LINK = re.compile(r"\[([^\]\n]+)\]\(([^\s)]+)\)")


def engineering_lessons():
    numbers = {}
    for page in sorted(ENGINEERING.glob("[0-9]*.md")):
        title = page.read_text(encoding="utf-8").splitlines()[0]
        number = ENGINEERING_NUMBER.match(title.removeprefix("# "))
        assert title.startswith("# ") and number, (page.name, title)
        numbers[page] = int(number[1])
    return numbers


def numbered_engineering_links(source, lessons):
    for label, target in MARKDOWN_LINK.findall(source.read_text(encoding="utf-8")):
        number = ENGINEERING_NUMBER.match(label)
        path = target.split("#", 1)[0].split("?", 1)[0]
        if not number or not path or ":" in path or path.startswith("//"):
            continue
        page = DOCS / path[1:] if path.startswith("/") else source.parent / path
        page = (page if page.suffix else page.with_suffix(".md")).resolve()
        if page in lessons:
            yield int(number[1]), page


def test_engineering_navigation_matches_lesson_numbers_and_order():
    lessons = engineering_lessons()
    assert lessons and sorted(lessons.values()) == list(range(1, len(lessons) + 1))
    expected = sorted((number, page) for page, number in lessons.items())

    home = list(dict.fromkeys(numbered_engineering_links(ENGINEERING / "README.md", lessons)))
    assert home == expected

    config = (DOCS / ".vitepress/config.mts").read_text(encoding="utf-8")
    sidebar = re.findall(
        r"""text\s*:\s*['"]([^'"]+)['"]\s*,\s*link\s*:\s*['"]/08_llm_engineering/([^/'"]+)['"]""",
        config,
    )
    assert [
        (label.split()[0], (ENGINEERING / path).with_suffix(".md"))
        for label, path in sidebar
    ] == [(f"8.{number}", page) for number, page in expected]

    for (_, page), next_lesson in zip(expected, expected[1:]):
        assert next_lesson in numbered_engineering_links(page, lessons), (page, next_lesson)


def test_numbered_links_to_engineering_lessons_match_the_destination_title():
    lessons = engineering_lessons()
    for source in DOCS.rglob("*.md"):
        if any(part in {".vitepress", "node_modules"} for part in source.relative_to(DOCS).parts):
            continue
        for number, page in numbered_engineering_links(source, lessons):
            assert number == lessons[page], (source.relative_to(ROOT), number, page.name)


@pytest.mark.parametrize("chapter", CHAPTERS)
def test_topic_order_and_sidebar_numbering_follow_chapter_home(chapter):
    home = (DOCS / chapter / "README.md").read_text()
    expected = re.findall(r"\]\(extensions/([^()]+)\.md\)", home)
    config = (DOCS / ".vitepress/config.mts").read_text()
    entries = re.findall(r"text: '([^']+)', link: '/" + re.escape(chapter)
                         + r"/extensions/([^']+)'", config)
    assert expected and [path for _, path in entries] == expected
    number = int(chapter[:2])
    assert [label.split()[0] for label, _ in entries] == [
        f"{number}.E{i}" for i in range(1, len(expected) + 1)
    ]


def test_site_home_points_to_references_before_contribution():
    home = (DOCS / "index.md").read_text().split("## 附录入口", 1)[1]
    contribution = "](/appendix/#参与贡献与查看审核记录)"
    assert home.index("](/appendix/G_glossary)") < home.index(contribution)


def test_appendix_sidebar_entries_are_reachable_from_the_appendix_home():
    config = (DOCS / ".vitepress/config.mts").read_text(encoding="utf-8")
    appendix = DOCS / "appendix"
    home = (appendix / "README.md").read_text(encoding="utf-8")
    entries = set(re.findall(r"""link\s*:\s*['"]/appendix/([^/'"#]+)['"]""", config))
    assert entries
    for entry in entries:
        page = f"{entry}.md"
        assert (appendix / page).is_file(), entry
        assert re.search(rf"\]\({re.escape(page)}(?:#[^)]+)?\)", home), entry


def test_old_appendix_url_keeps_its_compatibility_route():
    config = (DOCS / ".vitepress/config.mts").read_text(encoding="utf-8")
    assert not (DOCS / "appendix/INDEX.md").exists()
    assert "appendix/INDEX.md" not in config
    redirects = config.split("for (const oldPage of ['INDEX.html', 'legacy-navigation.html'])", 1)[1]
    assert 'location.replace("./" + location.search + location.hash)' in redirects
    assert not (DOCS / "public/appendix/index.html").exists()


def test_image_project_links_its_routes_and_companion_pages():
    project = PROJECTS / "image_text_retrieval"
    text = (project / "README.md").read_text()
    routes = ("retrieval-route", "alignment-route", "generation-route")
    positions = [text.index(f'id="{route}"') for route in routes]
    assert positions == sorted(positions)
    assert text.index("python -m projects.image_text_retrieval.main") < positions[0]

    linked_pages = set(re.findall(r"\]\(([^/()#]+\.md)(?:#[^)]+)?\)", text))
    missing = {page.name for page in project.glob("*.md")} - {"README.md"} - linked_pages
    assert not missing


def test_project_index_covers_project_entrypoints_and_uses_existing_make_targets():
    overview = (PROJECTS / "README.md").read_text()
    task_section = overview.split("## 按任务选择项目\n", 1)[1].split("\n## ", 1)[0]
    project_dirs = {path.parent.name for path in PROJECTS.glob("*/README.md")}
    linked_dirs = set(re.findall(r"\]\(([^/()]+)/README\.md(?:#[^)]+)?\)", task_section))
    assert linked_dirs == project_dirs

    makefile = (ROOT / "Makefile").read_text()
    targets = set(re.findall(r"^([\w-]+):", makefile, re.M))
    for row in task_section.splitlines():
        if not re.search(r"\]\([^/()]+/README\.md(?:#[^)]+)?\)", row):
            continue
        commands = re.findall(r"`make ([\w-]+)`", row)
        assert commands and set(commands) <= targets, row
