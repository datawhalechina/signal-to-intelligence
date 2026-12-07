"""Offline regression fixtures for the published-site link checker."""

import importlib.util
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "check_site_links", Path(__file__).resolve().parents[2] / "scripts/check_site_links.py"
)
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


@pytest.mark.parametrize("base", ["/", "/signal-to-intelligence/"])
def test_local_paths_unicode_fragments_and_external_resources(tmp_path, base):
    (tmp_path / "index.html").write_text(
        f'<a href="{base}math.html#a-2-%E6%A6%82%E7%8E%87">math</a>'
        '<img src="assets/图.svg?version=2">'
        '<a href="https://example.com/missing">external</a>'
        '<img src="data:image/png;base64,AA">', encoding="utf-8"
    )
    (tmp_path / "math.html").write_text('<h2 id="a-2-概率">math</h2>', encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/图.svg").write_text("<svg/>", encoding="utf-8")
    assert checker.check_site(tmp_path, base) == (2, [])


def test_detects_files_fragments_base_and_escape(tmp_path):
    (tmp_path / "index.html").write_text(
        '<a href="#old">old</a><img src="missing.svg">'
        '<a href="/wrong/page.html">base</a><a href="../outside.html">escape</a>',
        encoding="utf-8",
    )
    count, findings = checker.check_site(tmp_path, "/tutorial/")
    assert count == 4
    assert {item[2] for item in findings} == {
        "missing anchor", "missing file", "outside site base", "outside build directory"
    }


@pytest.mark.parametrize("old_page", ["INDEX.html", "legacy-navigation.html"])
def test_legacy_appendix_redirect_preserves_anchor_checks(tmp_path, old_page):
    (tmp_path / "entry.html").write_text(f'<a href="{old_page}#old">old</a>')
    (tmp_path / old_page).write_text(
        '<script>location.replace("./" + location.search + location.hash)</script>'
    )
    (tmp_path / "index.html").write_text('<span id="old"></span>')
    assert checker.check_site(tmp_path, "/") == (1, [])
    (tmp_path / "index.html").write_text('<h1>No old anchor</h1>')
    assert checker.check_site(tmp_path, "/")[1][0][2] == "missing anchor"


@pytest.mark.parametrize(("old_page", "section"), [
    ("B_cloud_deployment", "colab-notebook-setup"),
    ("B_docker_cnb", "容器运行"),
])
def test_retired_setup_pages_replace_obsolete_fragments(tmp_path, old_page, section):
    old_url = f"{old_page}.html?source=legacy#obsolete"
    (tmp_path / "index.html").write_text(f'<a href="{old_url}">old</a>', encoding="utf-8")
    (tmp_path / f"{old_page}.html").write_text(
        f'<script>location.replace("./B_environment_setup.html" + location.search + "#{section}")</script>',
        encoding="utf-8",
    )
    target = tmp_path / "B_environment_setup.html"
    target.write_text(f'<span id="{section}"></span>', encoding="utf-8")
    assert checker.check_site(tmp_path, "/") == (1, [])
    target.write_text("<h2>New section</h2>", encoding="utf-8")
    assert checker.check_site(tmp_path, "/")[1] == [("index.html", old_url, "missing anchor")]


def test_legacy_window_page_checks_fragment_on_canonical_page(tmp_path):
    (tmp_path / "index.html").write_text(
        '<a href="advanced_topics?source=old#滤波参数">old</a>', encoding="utf-8"
    )
    (tmp_path / "advanced_topics.html").write_text(
        '<script>location.replace("./window_and_filter_design.html" + '
        'location.search + location.hash)</script>'
        '<a href="./window_and_filter_design.html">new</a>', encoding="utf-8"
    )
    target = tmp_path / "window_and_filter_design.html"
    target.write_text('<h2 id="滤波参数">filter</h2>', encoding="utf-8")
    assert checker.check_site(tmp_path) == (2, [])
    target.write_text('<h2>filter</h2>', encoding="utf-8")
    assert checker.check_site(tmp_path)[1] == [
        ("index.html", "advanced_topics?source=old#滤波参数", "missing anchor")
    ]


@pytest.mark.parametrize(("old", "new", "fragment"), [
    ("01_why_llm_era", "01_overview", "卷积与注意力"),
    ("03_overview", "01_overview", "四条跨章节连接"),
    ("05_how_to_use_this_tutorial", "03_how_to_use_this_tutorial", "按什么顺序阅读和实践"),
    ("02_learning_paths", "02_learning_plan", "按目标选择"),
    ("task_learning_plan", "02_learning_plan", "task-0-准备本地环境"),
    ("04_tools_and_infrastructure", "03_how_to_use_this_tutorial", "工具链选择决策表"),
    ("02_qwen_vl", "03_multimodal_architecture", "sensor-fusion-and-attention"),
    ("03_high_resolution", "04_high_resolution", "generation-budget-case"),
    ("04_applications", "05_applications", "caption-replay"),
    ("05_case_studies", "06_case_studies", "independent-evaluation"),
    ("D_math_quick_reference", "A_math_reference", "d-1-章节前置总览"),
])
def test_renamed_lessons_check_fragments_on_the_current_pages(tmp_path, old, new, fragment):
    old_url = f"{old}?source=old#{fragment}"
    (tmp_path / "index.html").write_text(
        f'<a href="{old_url}">old</a>', encoding="utf-8"
    )
    (tmp_path / f"{old}.html").write_text(
        f'<script>location.replace("./{new}.html" + location.search + location.hash)</script>'
        f'<a href="./{new}.html">new</a>', encoding="utf-8"
    )
    target = tmp_path / f"{new}.html"
    target.write_text(f'<span id="{fragment}"></span>', encoding="utf-8")
    assert checker.check_site(tmp_path, "/") == (2, [])
    target.write_text(f"<h2>{fragment}</h2>", encoding="utf-8")
    assert checker.check_site(tmp_path, "/")[1] == [
        ("index.html", old_url, "missing anchor")
    ]


def test_extensionless_directory_and_readme_redirect(tmp_path):
    chapter = tmp_path / "chapter"
    chapter.mkdir()
    (tmp_path / "index.html").write_text(
        '<a href="chapter/README.html#practice">practice</a>'
        '<a href="chapter/">chapter</a><a href="chapter/topic">topic</a>', encoding="utf-8"
    )
    (chapter / "README.html").write_text('<script>location.replace("./index.html")</script>')
    (chapter / "index.html").write_text('<h2 id="practice">practice</h2>')
    (chapter / "topic.html").write_text('<h1>topic</h1>')
    assert checker.check_site(tmp_path) == (3, [])


def test_missing_redirect_target_is_not_silently_accepted(tmp_path):
    (tmp_path / "start.html").write_text('<a href="README.html#practice">practice</a>')
    (tmp_path / "README.html").write_text('<script>location.replace("./index.html")</script>')
    assert checker.check_site(tmp_path)[1][0][2] == "missing redirect target"


def test_empty_build_and_invalid_base_fail(tmp_path):
    with pytest.raises(ValueError, match="no built HTML"):
        checker.check_site(tmp_path)
    with pytest.raises(ValueError, match="base"):
        checker.check_site(tmp_path, "tutorial")
