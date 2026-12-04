"""Keep repeated chapter introductions tied to their primary explanations."""

from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


def read(name):
    return (DOCS / name).read_text(encoding="utf-8")


def test_attention_preview_links_to_calculation_instead_of_repeating_it():
    preview = read("03_deep_learning_fast/06_why_transformer_better.md")
    assert "../04_transformer/01_attention.md" in preview
    assert "\\operatorname{Attention}" not in preview
    assert "从网格特征到视觉 token" in preview


def test_language_model_sections_reference_primary_architecture_explanation():
    for name in ("01_pretraining.md", "03_model_families.md"):
        text = read(f"05_llm_basics/{name}")
        assert "../04_transformer/04_architecture.md" in text
        assert "| Encoder-only | BERT |" not in text


def test_task_finetuning_focuses_on_data_errors_and_evaluation():
    task = read("06_llm_applications/02_finetuning.md")
    assert "05_llm_basics/04_finetuning.md" in task
    assert "## 从错误样本确定训练目标与比较基线" in task
    assert "### 其他 PEFT 方法" not in task


def test_runtime_formulas_have_an_engineering_home():
    conceptual = read("05_llm_basics/extensions/inference_optimization.md")
    assert "因果自注意力" in conceptual and "完整重算" in conceptual
    assert "\\operatorname{clip}" not in conceptual
    assert "\\operatorname{clip}" in read("08_llm_engineering/01_quantization_distillation.md")
    assert "2BLTH_{kv}d_{head}b" in read("08_llm_engineering/02_inference_optimization.md")


def test_training_history_and_prompt_search_are_optional_topics():
    pretraining = read("05_llm_basics/01_pretraining.md")
    training = read("05_llm_basics/extensions/llm_training_details.md")
    assert "2018  GPT-1" not in pretraining
    assert "/assets/ch05_scaling_laws.png" not in pretraining
    assert "/assets/ch05_scaling_laws.png" in training
    assert "### Self-Consistency" not in read("06_llm_applications/01_prompt_engineering.md")
    assert "Self-Consistency" in read("06_llm_applications/extensions/prompt_search.md")


def test_math_topics_preserve_their_conditions_and_are_linked():
    estimation = read("01_dsp/07_signal_estimation.md")
    decomposition = read("01_dsp/08_matrix_decomposition.md")
    assert "extensions/estimation_bounds.md" in estimation
    assert "extensions/subspace_frequency_estimation.md" in decomposition
    assert "模型可辨识" in read("01_dsp/extensions/estimation_bounds.md")
    assert "\\mathbf Q_w^{\\mathsf H}" in read("01_dsp/extensions/subspace_frequency_estimation.md")


def test_special_topics_do_not_repeat_generic_algorithm_courses():
    graph = read("04_transformer/extensions/graph_theory_basics.md")
    vectors = read("04_transformer/extensions/vector_space_basics.md")
    assert "def dijkstra" not in graph
    assert "tree_data_structures.md" in graph
    assert "model.get_embeddings()" not in vectors
    assert "A_math_reference.md" in vectors


def test_case_studies_use_actual_saved_results_before_transfer_examples():
    cases = read("07_multimodal_llm/05_case_studies.md")
    assert "run-project-alignment-training" in cases
    assert "REAL_AUDIO_RESULTS.md" in cases
    assert "专题提供流程设计，模型结果由所选任务另行测量" in cases
    assert "ch07_case_studies.png" not in cases
    assert "ch07_case_studies.png" in read("07_multimodal_llm/extensions/multimodal_applications_advanced.md")


def test_prompt_examples_hold_task_and_query_fixed():
    prompt = read("06_llm_applications/01_prompt_engineering.md")
    comparison = prompt.split("Zero-shot（无示例）：", 1)[1].split("```", 1)[0]
    zero, few = comparison.split("Few-shot（有示例）：", 1)
    for text in (zero, few):
        assert "正面、负面或中性，只输出一个标签" in text
        assert "请分类：这家餐厅的食物让我失望。" in text
    assert "没有给出模型实测结果" in prompt


def test_multimodal_minimum_is_one_path_and_training_is_separate():
    chapter = read("07_multimodal_llm/README.md")
    minimum, advanced = chapter.split("### 可选训练：用配对数据训练小投影器", 1)
    assert "完成一条路径即可" in minimum
    assert "projects.image_text_retrieval.main" in minimum
    assert "projects.audio_event_detection.main" in minimum
    assert "alignment_training" not in minimum
    assert "alignment_training" in advanced
    assert "不计入音频路径的最低完成条件" in advanced


def test_intro_runs_offline_before_optional_model_selection():
    intro = read("00_introduction/04_tools_and_infrastructure.md")
    assert intro.index("## 各章实验需要哪些运行条件") < intro.index("## 工具链选择决策表")
    assert "首次学习可先读" in intro
    assert "按需阅读" in read("00_introduction/README.md")


def test_training_topic_forwarders_follow_the_actual_experiment():
    text = read("05_llm_basics/01_pretraining.md")
    assert "## Scaling Laws：" not in text
    assert "## GPT 系列演化：" not in text
    assert text.index("### 实验：从因果注意力训练到逐步生成") < text.index("## 选读：规模规律与训练路线")
    assert 'id="scaling-laws-规模与训练损失的经验关系"' in text
    assert 'id="gpt-系列演化-作为训练路线案例"' in text


def test_evaluation_topic_adds_records_instead_of_repeating_benchmark_catalogs():
    main = read("05_llm_basics/06_evaluation.md")
    topic = read("05_llm_basics/extensions/evaluation_survey.md")
    assert "基准测试-benchmark" in topic
    for name in ("MMLU", "HumanEval", "MT-Bench"):
        assert name in main
        assert name not in topic
    assert "| 维度 | 评估方法 | 代表 Benchmark |" not in main
    assert "事实性题目上的分数不能代替" in main
    for field in ("sample_id", "group_id", "raw_output", "scorer_version", "error_type"):
        assert field in topic
    assert "无法评分的样本保留在总任务数中" in topic
    assert "另列该子集分母与覆盖率" in topic
    assert "假设计数" in topic and "7/18" in topic and "18/20" in topic
    assert "另一组样本检查调整后的裁判" in topic
    assert "../../08_llm_engineering/04_evaluation_benchmark.md" in topic


def test_evaluation_topic_preserves_old_section_anchors():
    topic = read("05_llm_basics/extensions/evaluation_survey.md")
    for anchor in ("根据目标任务选择样本和评分方法", "数据污染与切分", "自动指标",
                   "人工比较", "llm-as-judge", "运行指标", "最小评估记录"):
        assert "{#" + anchor + "}" in topic
    assert 'id="常见评测类型"' in topic
    main = read("05_llm_basics/06_evaluation.md")
    assert "{#按知识、解题、代码、指令与安全任务组织评测}" in main


def test_optimizer_topic_keeps_gradient_conditions_not_system_checklists():
    optimization = read("02_optimization/extensions/advanced_optimization.md")
    training = read("05_llm_basics/extensions/llm_training_details.md")
    assert optimization.startswith("# 第 2 章扩展：二阶方法、学习率调度与正则化")
    assert "5/3" in optimization and "按各份有效样本数加权" in optimization
    assert "更新次数、数据访问量与计算代价" in optimization
    assert "| 恢复状态 |" not in optimization
    assert "| 恢复状态 |" in training
    assert "| 流水线并行 |" not in optimization
    assert "| 流水线并行 |" in training
    assert r"B_{\mathrm{global}}=N_{\mathrm{DP}}\,b\,K" in training
    assert "不是总设备数" in training
    assert "随机状态、数据游标" in training
    for anchor in ("e2-7-分布式训练的优化边界", "e2-8-llm-训练中的检查表", "数据并行", "张量、流水线与参数分片"):
        assert "{#" + anchor + "}" in optimization
    assert 'id="联邦学习"' in optimization
    assert "#e2-7-分布式训练的优化边界" in training
    assert "#保存训练配置与恢复状态" in optimization


def test_multimodal_topic_adds_training_contracts_instead_of_repeating_encoders():
    main = read("07_multimodal_llm/01_vision_language.md")
    topic = read("07_multimodal_llm/extensions/multimodal_training_details.md")
    assert "只有一条标注正描述" in main
    assert "## ViT 如何把图像变成 patch 序列" in main
    assert "N'_v" not in topic
    assert "../02_qwen_vl.md" in topic
    for phrase in ("不随机拆散文本行", "冻结语言模型权重", "求导路径",
                   "默认入口仍使用每图一条精确描述", "正样本等权",
                   "该实验已有独立划分和运行记录"):
        assert phrase in topic
    for anchor in ("对比学习目标", "数据管线", "视觉表示如何接入语言模型", "分阶段训练", "评测拆分"):
        assert "{#" + anchor + "}" in topic
