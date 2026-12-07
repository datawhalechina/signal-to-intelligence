"""Check key learner entry points and the references behind them."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


def read(path):
    return (DOCS / path).read_text(encoding="utf-8")


def test_readme_links_to_the_task_plan():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "](docs/00_introduction/02_learning_plan.md#task-0)" in readme


def test_introduction_learning_plan_offers_a_direct_link_to_task_zero():
    paths = read("00_introduction/02_learning_plan.md")
    assert "](#task-0)" in paths
    assert 'id="task-0"' in paths


def test_chapter_homes_link_directly_to_offline_exercises():
    routes = {
        "02_optimization": ("01_gradient_descent.md#实验-用验证误差选学习率-再评价测试结果",),
        "03_deep_learning_fast": ("02_cnn_essence.md#固定同一输入-比较训练前后的表示与预测",),
        "04_transformer": ("01_attention.md#three-position-aggregation",),
        "05_llm_basics": ("01_pretraining.md#tiny-attention-lm",),
        "06_llm_applications": (
            "01_prompt_engineering.md#实验-同一批告警日志-增加四条示例后发生什么",
            "04_agent.md#实验-运行规则模拟的工具循环-查看调用记录",
        ),
        "07_multimodal_llm": (
            "01_vision_language.md#项目实践-比较图文配对和表示遗漏的影响",
            "02_signal_language_alignment.md#最低实践任务",
            "05_applications.md#caption-replay",
        ),
    }
    for chapter, targets in routes.items():
        home = read(f"{chapter}/README.md")
        for target in targets:
            assert f"]({target})" in home, (chapter, target)


def test_sampling_and_alignment_training_have_separate_reading_entries():
    llm = read("05_llm_basics/README.md")
    multimodal = read("07_multimodal_llm/README.md")
    assert "](extensions/tokenization_and_sampling.md#prefix-temperature-practice)" in llm
    assert "](extensions/multimodal_training_details.md)" in multimodal


def test_chapter_eight_opens_the_saved_cpu_baseline_before_other_experiments():
    chapter = read("08_llm_engineering/README.md")
    assert "](04_evaluation_benchmark.md#text-cpu-baseline)" in chapter
    practice = read("08_llm_engineering/04_evaluation_benchmark.md")
    first, references = practice.split('id="text-cpu-baseline"', 1)[1].split(
        'id="baseline-reference-truth"', 1
    )
    assert "python -m projects.prompt_comparison.workstation" in first
    assert "](../../projects/prompt_comparison/README.md#工作站测量-任务调用与固定形状探针)" in first
    assert 'id="workstation-cpu-baseline"' in references


def test_appendix_links_to_setup_and_optional_runtime_guides():
    home = read("appendix/README.md")
    assert "](B_environment_setup.md#选择运行方式)" in home
    assert "](A_math_reference.md#各章需要哪些数学基础)" in home
    setup = read("appendix/B_environment_setup.md")
    assert "](#colab-notebook-setup)" in setup
    assert 'id="容器运行"' in setup and "](../../deploy/README.md)" in setup
    assert "python code/ch04_transformer/self_attention.py --output " in setup
    assert "](E_project_maintenance.md#发布前检查)" in setup


def test_runtime_guides_link_to_their_setup_commands():
    local = read("appendix/B_local_inference.md")
    assert "](B_model_sources.md#hugging-face)" in local
    guide = read("appendix/C_code_guide.md")
    assert "](B_api_configuration.md#运行第-5-章-api-实验)" in guide
    assert "](B_local_inference.md#配置环境变量与运行第-5-章实验)" in guide


def test_retired_environment_pages_keep_site_routes():
    config = read(".vitepress/config.mts")
    for name, anchor in (("B_cloud_deployment", "colab-notebook-setup"), ("B_docker_cnb", "容器运行")):
        assert not (ROOT / f"docs/appendix/{name}.md").exists()
        assert f"['{name}.html', '{anchor}'" in config


def test_code_guide_keeps_credentials_out_of_output_and_links_notebook_setup():
    guide = read("appendix/C_code_guide.md")
    assert "print(os.environ.get('OPENAI_API_KEY'))" not in guide
    assert "](../../notebooks/README.md)" in guide
    notebook_guide = (ROOT / "notebooks/README.md").read_text(encoding="utf-8")
    assert "](../docs/appendix/B_environment_setup.md#colab-notebook-setup)" in notebook_guide


def test_detection_and_segmentation_link_to_the_project_and_geometry_extension():
    yolo = read("03_deep_learning_fast/03_yolo_detection.md")
    assert "](../../projects/vision_detection_comparison/README.md)" in yolo
    assert "](04_image_segmentation.md)" in yolo
    segmentation = read("03_deep_learning_fast/04_image_segmentation.md")
    assert "](extensions/vision_geometry_and_3d.md#sam-提供二维区域-不直接提供三维结构)" in segmentation


def test_vision_language_keeps_the_patch_count_formula_and_spatial_metrics_anchor():
    section = read("07_multimodal_llm/01_vision_language.md")
    assert "$O(N^2d)$" in section
    assert r"N=\left\lceil" in section
    assert 'id="分别检查图文匹配、区域定位与空间测量"' in section


def test_vision_geometry_keeps_stereo_depth_formula_and_links_the_mask_lesson():
    section = read("03_deep_learning_fast/extensions/vision_geometry_and_3d.md")
    assert r"Z=\frac{fB}{d}" in section
    assert "](../04_image_segmentation.md#sam-怎样把图像表示与视觉提示组合成候选掩码)" in section


def test_data_mining_section_is_reachable_from_chapter_home_and_sidebar():
    chapter = read("02_optimization/README.md")
    vitepress = read(".vitepress/config.mts")
    assert "](08_data_mining_patterns.md)" in chapter
    assert "link: '/02_optimization/08_data_mining_patterns'" in vitepress
