"""Check public repository metadata and project entry points."""

import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[2]
STALE_LINK_PATTERNS = (
    "github.com/your-repo",
    "github.com/lynn_jingjing/signal-to-intelligence",
)


def project_metadata():
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]


def test_readme_metadata_matches_pyproject():
    project = project_metadata()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    major_minor = ".".join(project["version"].split(".")[:2])

    version_lines = re.findall(r"(?m)^\*\*[^*\n]+\*\*\s+v(\d+\.\d+)(?:\.\d+)?[ \t]*$", readme)
    assert version_lines in ([], [major_minor])
    assert f"]({project['urls']['Documentation']})" in readme
    clone = re.search(r"(?m)^git clone\s+(\S+)", readme)
    assert clone is not None and clone[1].removesuffix(".git") == project["urls"]["Repository"]


def test_public_authorship_and_license_metadata_are_explicit():
    project = project_metadata()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert {author["name"] for author in project["authors"]} == {"Datawhale", "lynn_jingjing"}
    assert project["license"]["text"] == "CC-BY-NC-SA-4.0"
    assert "https://creativecommons.org/licenses/by-nc-sa/4.0/" in readme
    assert not any("MIT License" in classifier for classifier in project.get("classifiers", []))


def test_vitepress_links_match_pyproject():
    project = project_metadata()
    config = (ROOT / "docs/.vitepress/config.mts").read_text(encoding="utf-8")
    repository = project["urls"]["Repository"]

    assert f"link: '{repository}'" in config
    assert f"pattern: '{repository}/blob/main/docs/:path'" in config
    github_links = set(re.findall(r"https://github.com/[^'\"\s]+", config))
    assert all(link == repository or link.startswith(repository + "/") for link in github_links)


def test_no_stale_repository_links():
    checked_files = [
        *ROOT.glob("*.md"),
        *ROOT.glob("*.toml"),
        *ROOT.glob("*.json"),
        *ROOT.glob(".github/workflows/*"),
        *ROOT.glob("docs/**/*.md"),
        *ROOT.glob("docs/.vitepress/**/*.mts"),
    ]
    findings = []
    for path in checked_files:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            for pattern in STALE_LINK_PATTERNS:
                if pattern in text:
                    findings.append((path.relative_to(ROOT), pattern))
    assert not findings


def test_chapter_homepages_have_one_source_and_site_routes():
    docs = ROOT / "docs"
    config = (docs / ".vitepress/config.mts").read_text(encoding="utf-8")
    chapters = {path.name for path in docs.glob("0[0-8]_*") if path.is_dir()}
    source_list = re.search(r"const chapterHomeSources\s*=\s*\[([^]]+)\]", config)
    assert source_list
    mapped = set(re.findall(r"'(0[0-8]_[^']+)'", source_list[1]))
    assert sorted(chapter[:2] for chapter in chapters) == [f"{n:02}" for n in range(9)]
    assert mapped == chapters
    for chapter in chapters:
        assert (docs / chapter / "README.md").is_file()
        assert not (docs / chapter / "index.md").exists()
    assert "chapterHomeSources.map" in config
    assert (docs / "index.md").is_file()


def test_project_index_links_the_mining_example_and_spatial_perception():
    roadmap = (ROOT / "projects/README.md").read_text(encoding="utf-8")
    assert "](../code/ch02_optimization/data_mining_patterns.py)" in roadmap
    assert "](../docs/02_optimization/08_data_mining_patterns.md)" in roadmap
    assert "](spatial_perception/README.md)" in roadmap


def test_multimodal_projects_have_make_targets_and_chapter_entrypoints():
    roadmap = (ROOT / "projects/README.md").read_text(encoding="utf-8")
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = set(re.findall(r"(?m)^([\w-]+):", makefile))
    for name, lesson in (("image_text_retrieval", "01_vision_language"),
                         ("audio_event_detection", "02_signal_language_alignment")):
        target = name.replace("_", "-")
        text = (ROOT / "docs/07_multimodal_llm" / (lesson + ".md")).read_text(encoding="utf-8")
        assert re.search(r"\]\(\.\./\.\./projects/" + name + r"/README\.md(?:#[^)]*)?\)", text)
        assert f"make run-project-{target}" in roadmap
        assert {f"run-project-{target}", f"lint-project-{target}"} <= targets
    for report in (
        "image_text_retrieval/COCO_RESULTS.md",
        "image_text_retrieval/REAL_ALIGNMENT.md",
        "image_text_retrieval/README.md#generation-route",
        "audio_event_detection/REAL_AUDIO_RESULTS.md",
    ):
        assert f"]({report})" in roadmap


def test_coco_protocol_and_report_are_reachable_from_the_chapter_evaluation():
    project = ROOT / "projects/image_text_retrieval"
    report = (project / "COCO_RESULTS.md").read_text(encoding="utf-8")
    assert "](COCO_RETRIEVAL.md)" in report
    protocol = (project / "COCO_RETRIEVAL.md").read_text(encoding="utf-8")
    assert "--download-images" in protocol and "--allow-model-download" in protocol

    chapter = ROOT / "docs/07_multimodal_llm"
    home = (chapter / "README.md").read_text(encoding="utf-8")
    assert "](06_case_studies.md#independent-evaluation)" in home
    evaluation = (chapter / "06_case_studies.md").read_text(encoding="utf-8")
    assert "](../../projects/image_text_retrieval/COCO_RESULTS.md)" in evaluation
