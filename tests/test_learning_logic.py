"""Guards for learning prerequisites and evidence-backed cross-chapter claims."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return (ROOT / "docs" / name).read_text(encoding="utf-8")


def test_multimodal_route_names_attention_and_language_prerequisites():
    paths = read("00_introduction/02_learning_paths.md")
    assert "第3章 → 第4章 → 5.1 → 第7章" in paths
    assert "第3章后进入第7章" not in paths
    assert "文本应用可从第 6 章直接进入第 8 章" in paths


def test_dsp_already_estimates_parameters_and_probability_claim_is_scoped():
    overview = read("00_introduction/03_overview.md")
    chapter = read("03_deep_learning_fast/README.md")
    assert "第 1 章已经包含数据估计" in overview
    assert "SVM" in overview and "额外校准" in overview
    assert "线性分类器、神经网络分类器和语言模型都输出条件分布" not in overview
    assert "第 1 章选择信号变换，第 2 章学习参数" not in chapter


def test_chapter_two_explains_model_and_validation_before_optimizer_details():
    section = read("02_optimization/01_gradient_descent.md")
    assert section.index("模型 |") < section.index("## 梯度和学习率")
    assert "训练、验证和测试数据分别做什么" in section
    assert "验证集" in section and "测试集" in section


def test_fluency_and_device_feasibility_do_not_prove_alignment_or_diagnosis():
    signal = read("07_multimodal_llm/02_signal_language_alignment.md")
    edge = read("08_llm_engineering/06_edge_multimodal_deployment.md")
    assert "说明语言能力保住了" not in signal
    assert "流畅性不能单独证明语言能力保持" in signal
    assert "端侧可运行性是系统要求，不是对齐质量的替代指标" in edge
    assert "硬件算子、带宽、缓存或运行时" in edge


def test_repository_only_guides_are_not_published_as_missing_site_pages():
    config = (ROOT / "docs/.vitepress/config.mts").read_text()
    assert "(notebooks|deploy)" in config
    assert "logo: '/datawhale-logo.png'" not in config
