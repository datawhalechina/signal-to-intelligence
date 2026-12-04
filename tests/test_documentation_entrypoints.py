"""Validate public entrypoints, local links, notebooks, and Make targets."""

import re
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def markdown_files():
    yield ROOT / "README.md"
    yield from DOCS.rglob("*.md")
    yield ROOT / "notebooks/README.md"
    yield from (ROOT / "projects").rglob("*.md")


def local_target_candidates(source: Path, raw_target: str):
    target = raw_target.strip().strip("<>")
    if not target or target.startswith("#"):
        return []
    if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):
        return []

    path_part = unquote(target.split("#", 1)[0].split("?", 1)[0])
    if not path_part:
        return []

    if path_part.startswith("/"):
        relative = path_part.removeprefix("/")
        if relative.startswith(("assets/", "diagrams/")):
            base = DOCS / "public" / relative
        else:
            base = DOCS / relative
    else:
        base = source.parent / path_part

    candidates = [base]
    if not base.suffix:
        candidates.extend([base.with_suffix(".md"), base / "index.md", base / "README.md"])
    return candidates


def test_local_markdown_links_resolve_to_files_or_routes():
    broken = []
    seen = set()
    for source in markdown_files():
        if not source.is_file() or source in seen:
            continue
        seen.add(source)
        text = source.read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), 1):
            for raw_target in LINK_PATTERN.findall(line):
                candidates = local_target_candidates(source, raw_target)
                if candidates and not any(candidate.exists() for candidate in candidates):
                    broken.append(
                        f"{source.relative_to(ROOT)}:{line_number} -> {raw_target}"
                    )
    assert broken == []


def test_quickstart_commands_have_make_targets():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = set(re.findall(r"^([a-zA-Z0-9_-]+):", makefile, re.MULTILINE))

    for command in re.findall(r"\bmake ([a-zA-Z0-9_-]+)", readme):
        assert command in targets, command


def test_readme_prioritizes_learning_before_local_setup():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    ordered_sections = (
        "## 如何开始",
        "## 本地运行",
        "## 学习主线",
        "## 章节导航",
        "## 项目实践",
        "## 仓库结构与贡献",
        "## LICENSE",
    )

    positions = [readme.index(section) for section in ordered_sections]
    assert positions == sorted(positions)
    assert "tutorial-roadmap-mobile.svg" in readme


def test_introduction_links_to_current_local_run_section():
    introduction = (DOCS / "00_introduction/README.md").read_text(encoding="utf-8")
    tools = (DOCS / "00_introduction/04_tools_and_infrastructure.md").read_text(
        encoding="utf-8"
    )

    for content in (introduction, tools):
        assert "../../README.md#quick-start" not in content
        assert "../../README.md#本地运行" in content


def test_documented_notebooks_exist():
    usage = (DOCS / "00_introduction/05_how_to_use_this_tutorial.md").read_text(
        encoding="utf-8"
    )
    notebook_names = set(re.findall(r"`([^`]+\.ipynb)`", usage))

    assert len(notebook_names) == 8
    for name in notebook_names:
        assert (ROOT / "notebooks" / name).is_file(), name


def test_chapter_eight_make_target_runs_all_documented_scripts():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    target_body = makefile.split("run-exp-ch08:\n", 1)[1].split("\n\n", 1)[0]
    expected = {
        "quantization_demo.py",
        "inference_benchmark.py",
        "cost_calculator.py",
        "llm_engineering_demo.py",
    }

    assert expected == set(re.findall(r"ch08_llm_engineering/([^\s]+\.py)", target_body))


def test_chapter_eight_practice_distinguishes_simulation_from_measurement():
    chapter = (DOCS / "08_llm_engineering/README.md").read_text(encoding="utf-8")

    assert "教学价格或预设时延计算估算值" in chapter
    assert "音频实验测量检索结果、数组存储和本机运行时间" in chapter
    assert "设备峰值内存与功耗需在目标设备上另行测量" in chapter
    assert "推理基准脚本" not in chapter


def test_code_guide_does_not_expose_secrets_or_unverified_cloud_entrypoints():
    guide = (DOCS / "appendix/C_code_guide.md").read_text(encoding="utf-8")

    assert "print(os.environ.get('OPENAI_API_KEY'))" not in guide
    assert "推荐：** CNB" not in guide
    assert "Colab 有免费 T4 GPU" not in guide
    assert "当前没有经过维护者验证的 CNB 一键入口" in guide


def test_maintained_core_sections_use_semantic_headings():
    maintenance = (DOCS / "appendix/E_project_maintenance.md").read_text(
        encoding="utf-8"
    )
    assert "这些只是内容职责，不是可以直接复制的标题模板" in maintenance
    assert "实验标题应说明要改变或比较什么" in maintenance

    guarded_paths = (
        DOCS / "03_deep_learning_fast/03_yolo_detection.md",
        DOCS / "07_multimodal_llm/01_vision_language.md",
        DOCS / "03_deep_learning_fast/extensions/vision_geometry_and_3d.md",
        DOCS / "03_deep_learning_fast/04_image_segmentation.md",
    )
    placeholder_heading = re.compile(
        r"^#{2,3} (技术背景|概念与机制|实验或案例|优势与局限|为什么需要这一节)$",
        re.MULTILINE,
    )
    for path in guarded_paths:
        content = path.read_text(encoding="utf-8")
        assert placeholder_heading.search(content) is None, path

    yolo = guarded_paths[0].read_text(encoding="utf-8")
    assert "## YOLO 如何联合产生类别、目标分数与边界框" in yolo
    assert "## NMS 如何把重复候选整理为最终检测框" in yolo
    assert "## 项目案例：在相同图片和指标下比较 YOLO 与 DETR" in yolo

    vision_language = guarded_paths[1].read_text(encoding="utf-8")
    assert "## 图像和文本为什么不能直接比较" in vision_language
    assert "## 检索接口与语言生成接口解决不同问题" in vision_language
    assert "## 如何验证视觉—语言对齐是否有效" in vision_language

    vision_geometry = guarded_paths[2].read_text(encoding="utf-8")
    assert "## PnP 解决的是已知三维点下的相机位姿" in vision_geometry
    assert "## 三角化利用多条视线恢复三维点" in vision_geometry
    assert "## SAM 提供二维区域，不直接提供三维结构" in vision_geometry

    segmentation = guarded_paths[3].read_text(encoding="utf-8")
    assert "## 语义、实例和提示驱动分割输出什么" in segmentation
    assert "## SAM 怎样把图像表示与视觉提示组合成候选掩码" in segmentation
    assert "## 二维掩码怎样参与三维重建" in segmentation


def test_vision_language_section_avoids_misleading_shortcuts():
    section = (DOCS / "07_multimodal_llm/01_vision_language.md").read_text(
        encoding="utf-8"
    )

    assert "不需要显式的对齐标签" not in section
    assert "不能处理多模态" not in section
    assert "Top-1准确率 > 90%" not in section
    assert "$O(N^2d)$" in section
    assert "图文配对本身就是监督信号" in section
    assert "## 分别检查图文匹配、区域定位与空间测量" in section
    assert "深度、位姿和跨视图关系" in section
    assert "N=\\left\\lceil" in section
    assert "较小的 $\\tau$" in section
    assert "N=left\\lceil" not in section


def test_vision_geometry_separates_geometry_depth_and_segmentation_roles():
    section = (
        DOCS / "03_deep_learning_fast/extensions/vision_geometry_and_3d.md"
    ).read_text(encoding="utf-8")

    assert "PnP 不是“从一组普通图像直接生成三维模型”的算法" in section
    assert "Z=\\frac{fB}{d}" in section
    assert "SAM 本身不估计相机内外参" in section
    assert "单目学习深度" in section
    assert "Bundle Adjustment" in section


def test_data_mining_section_keeps_representation_and_validation_boundaries():
    section = (DOCS / "02_optimization/08_data_mining_patterns.md").read_text(
        encoding="utf-8"
    )
    chapter = (DOCS / "02_optimization/README.md").read_text(encoding="utf-8")
    vitepress = (DOCS / ".vitepress/config.mts").read_text(encoding="utf-8")

    assert "先定义样本、特征与分析粒度" in section
    assert "特征尺度怎样改变距离" in section
    assert "异常分数不是故障概率" in section
    assert "用配对文本的排名评价语言对齐" in section
    assert "08_data_mining_patterns.md" in chapter
    assert "/02_optimization/08_data_mining_patterns" in vitepress
