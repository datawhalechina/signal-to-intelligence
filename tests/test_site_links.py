"""Offline regression fixtures for the published-site link checker."""

import importlib.util
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "check_site_links", Path(__file__).resolve().parents[1] / "scripts/check_site_links.py"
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


def test_legacy_appendix_redirect_preserves_anchor_checks(tmp_path):
    (tmp_path / "index.html").write_text('<a href="INDEX.html#old">old</a>')
    (tmp_path / "INDEX.html").write_text('<script>location.replace("./legacy-navigation.html" + location.hash)</script>')
    (tmp_path / "legacy-navigation.html").write_text('<span id="old"></span>')
    assert checker.check_site(tmp_path, "/") == (1, [])
    (tmp_path / "legacy-navigation.html").write_text('<h1>No old anchor</h1>')
    assert checker.check_site(tmp_path, "/")[1][0][2] == "missing anchor"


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
