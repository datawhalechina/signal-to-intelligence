"""Tests for project metadata consistency."""

import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
STALE_LINK_PATTERNS = (
    "github.com/your-repo",
    "github.com/lynn_jingjing/signal-to-intelligence",
)
CHAPTER_DIRS = (
    "00_introduction",
    "01_dsp",
    "02_optimization",
    "03_deep_learning_fast",
    "04_transformer",
    "05_llm_basics",
    "06_llm_applications",
    "07_multimodal_llm",
    "08_llm_engineering",
)


def project_metadata():
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]


def test_readme_metadata_matches_pyproject():
    project = project_metadata()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    major_minor = ".".join(project["version"].split(".")[:2])

    assert f"**版本：** v{major_minor}" in readme
    assert f"📖 **在线文档：** {project['urls']['Documentation']}" in readme
    assert f"🔗 **GitHub 仓库：** {project['urls']['Repository']}" in readme


def test_public_authorship_and_license_metadata_are_explicit():
    project = project_metadata()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    author_names = {author["name"] for author in project["authors"]}

    assert author_names == {"Datawhale", "lynn_jingjing"}
    assert project["license"]["text"] == "CC-BY-NC-SA-4.0"
    assert "CC BY-NC-SA 4.0" in readme
    assert "MIT License" not in project.get("classifiers", [])


def test_vitepress_links_match_pyproject():
    project = project_metadata()
    config = (ROOT / "docs/.vitepress/config.mts").read_text(encoding="utf-8")
    repository = project["urls"]["Repository"]

    assert f"link: '{repository}'" in config
    assert f"pattern: '{repository}/blob/main/docs/:path'" in config

    github_links = set(re.findall(r"https://github.com/[^'\\\"]+", config))
    unexpected_links = {
        link
        for link in github_links
        if link.startswith("https://github.com/")
        and not link.startswith(repository)
    }
    assert unexpected_links == set()


def test_no_stale_repository_links():
    checked_files = [
        *ROOT.glob("*.md"),
        *ROOT.glob("*.toml"),
        *ROOT.glob("*.json"),
        *ROOT.glob(".github/workflows/*"),
        *ROOT.glob("docs/**/*.md"),
        *ROOT.glob("docs/.vitepress/**/*.mts"),
    ]

    stale_matches = []
    for path in checked_files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in STALE_LINK_PATTERNS:
            if pattern in text:
                stale_matches.append(f"{path.relative_to(ROOT)} contains {pattern}")

    assert stale_matches == []


def test_chapter_homepages_have_one_source_and_site_routes():
    config = ROOT.joinpath("docs/.vitepress/config.mts").read_text(encoding="utf-8")
    for chapter in CHAPTER_DIRS:
        chapter_dir = ROOT / "docs" / chapter
        assert chapter_dir.joinpath("README.md").is_file()
        assert not chapter_dir.joinpath("index.md").exists()
        assert f"'{chapter}'" in config
    assert "`${chapter}/README.md`, `${chapter}/index.md`" in config
    assert ROOT.joinpath("docs/index.md").is_file()


def test_public_tutorial_has_no_prescriptive_study_time_or_empty_placeholders():
    checked_files = [ROOT / "README.md", *ROOT.glob("docs/**/*.md")]
    forbidden = (
        "**学习时间：**",
        "**预计时长：**",
        "## 每天的学习流程",
        "## 每周的学习计划",
        "TBD - 即将补充",
        "（待补充）",
        "<repo-url>",
    )

    matches = []
    for path in checked_files:
        text = path.read_text(encoding="utf-8")
        for marker in forbidden:
            if marker in text:
                matches.append(f"{path.relative_to(ROOT)} contains {marker}")

    assert matches == []

    time_range = re.compile(r"\b\d+\s*[-–]\s*\d+\s*(?:h|小时)\b", re.IGNORECASE)
    learning_terms = ("学习", "通道", "路径", "预计", "建议时长")
    timed_lines = []
    for path in checked_files:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if time_range.search(line) and any(term in line for term in learning_terms):
                timed_lines.append(f"{path.relative_to(ROOT)}:{line_number}")

    assert timed_lines == []


def test_docs_do_not_duplicate_release_dates():
    dated_pages = []
    for path in ROOT.glob("docs/**/*.md"):
        if "**最后更新：**" in path.read_text(encoding="utf-8"):
            dated_pages.append(str(path.relative_to(ROOT)))

    assert dated_pages == []


def test_project_roadmap_does_not_promote_single_data_mining_demo_too_early():
    roadmap = (ROOT / "projects/README.md").read_text(encoding="utf-8")

    assert "不立即创建 `signal_pattern_mining/` 项目目录" in roadmap
    assert "把参考正常数据、阈值选择和最终测试集分开" in roadmap
    assert "多视图 Bundle Adjustment" in roadmap


def test_image_text_retrieval_project_is_routed_from_tutorial_and_makefile():
    roadmap = (ROOT / "projects/README.md").read_text(encoding="utf-8")
    chapter = (ROOT / "docs/07_multimodal_llm/01_vision_language.md").read_text(
        encoding="utf-8"
    )
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    assert "`image_text_retrieval/` 已完成合成配对基线" in roadmap
    assert "已完成固定小图库的真实推理与助手错误样本检查" in roadmap
    assert "前 3 图经助手检查，独立人工事实复核待做" in roadmap
    assert "../../projects/image_text_retrieval/README.md" in chapter
    assert "run-project-image-text-retrieval:" in makefile
    assert "lint-project-image-text-retrieval:" in makefile


def test_public_retrieval_stage_is_explicit_and_remaining_work_is_split():
    project = (ROOT / "projects/image_text_retrieval/COCO_RETRIEVAL.md").read_text()
    plan = (ROOT / "docs/appendix/E_construction_history.md").read_text()
    assert "首次真实 CLIP 推理" in project
    report = (ROOT / "projects/image_text_retrieval/COCO_RESULTS.md").read_text()
    assert "没有训练或配置选型" in report
    assert "不能用这 50 张评价图片调参" in report
    chapter_home = (ROOT / "docs/07_multimodal_llm/README.md").read_text()
    assert "../../projects/image_text_retrieval/COCO_RESULTS.md" in chapter_home
    assert "真实权重实测待验证" not in chapter_home
    assert "下一项实测增量是 P2-D3" not in plan
    assert "不是官方 COCO 检索基准" in project
    assert "--download-images" in project and "--allow-model-download" in project
    for task in ("P1-A1", "P1-A2", "P1-B1", "P1-B2", "P1-B3", "P1-C1", "P1-C2",
                 "P2-D1", "P2-D2", "P2-D3", "P2-D4", "P2-E1", "P2-E2", "P2-E3",
                 "P2-E4", "P2-F1", "P2-F2", "P1-G1"):
        assert task in plan
    for path in ("README.md", "docs/index.md"):
        text = (ROOT / path).read_text()
        assert "projects/image_text_retrieval/README.md" in text
        assert "projects/prompt_comparison/README.md" in text
        assert "结果及验证范围" in text
    image_home = (ROOT / "projects/image_text_retrieval/README.md").read_text()
    assert "GENERATION_BUDGET_RESULTS.md" in image_home
    assert "AUTOMATIC_CAPTION_CHECKS.md" in image_home
    assert "真实特征训练仍未完成" not in plan
    assert "reviewer_01引导式人工记录" in plan
    assert "P2-F4" in plan and "90次计时" in plan


def test_audio_event_project_is_routed_without_expanding_every_sensor_modality():
    roadmap = (ROOT / "projects/README.md").read_text(encoding="utf-8")
    chapter = (ROOT / "docs/07_multimodal_llm/02_signal_language_alignment.md").read_text(
        encoding="utf-8"
    )
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    assert "`audio_event_detection/` 已完成第一版离线基线" in roadmap
    assert "IMU 和振动只作为接口迁移说明" in roadmap
    assert "../../projects/audio_event_detection/README.md" in chapter
    assert "run-project-audio-event-detection:" in makefile
    assert "lint-project-audio-event-detection:" in makefile
