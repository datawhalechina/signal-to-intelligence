"""Keep chapter handoffs connected to the relevant lessons and evidence."""

from pathlib import Path
import re

DOCS = Path(__file__).resolve().parents[2] / "docs"


def read(name):
    return (DOCS / name).read_text(encoding="utf-8")


def test_attention_preview_links_to_the_worked_calculation():
    preview = read("03_deep_learning_fast/06_why_transformer_better.md")
    assert "](../04_transformer/01_attention.md#three-position-aggregation)" in preview


def test_vision_bridge_links_to_alignment_and_the_model_interface():
    preview = read("03_deep_learning_fast/06_why_transformer_better.md")
    for target in ("01_vision_language.md", "03_multimodal_architecture.md"):
        assert f"](../07_multimodal_llm/{target})" in preview


def test_concept_transfer_examples_are_linked_from_overview_and_glossary():
    common = (
        "../02_optimization/02_adaptive_optimizers.md#lms-update",
        "../02_optimization/05_linear_logistic_regression.md#map-regularization",
        "../07_multimodal_llm/01_vision_language.md#retrieval-rejection",
        "../07_multimodal_llm/03_multimodal_architecture.md#sensor-fusion-and-attention",
    )
    overview = read("00_introduction/01_overview.md")
    glossary = read("appendix/G_glossary.md")
    for target in common:
        assert f"]({target})" in overview and f"]({target})" in glossary, target
    for target in (
        "../01_dsp/08_matrix_decomposition.md#task-information-retention",
        "../04_transformer/01_attention.md#correlation-and-qk",
        "../05_llm_basics/06_evaluation.md#probability-calibration",
        "../07_multimodal_llm/04_high_resolution.md#sampling-and-patches",
    ):
        assert f"]({target})" in overview
    assert "](../04_transformer/01_attention.md#correlation-and-qk)" in read("01_dsp/06_signal_detection.md")


def test_language_model_sections_reference_primary_architecture_explanation():
    for name in ("01_pretraining.md", "03_model_families.md"):
        text = read(f"05_llm_basics/{name}")
        assert re.search(r"\]\(\.\./04_transformer/04_architecture\.md(?:#[^)]+)?\)", text), name


def test_task_finetuning_links_the_update_and_evaluation_experiments():
    task = read("06_llm_applications/02_finetuning.md")
    assert "](../05_llm_basics/04_finetuning.md#实验-从矩阵说明进入真实更新与重载)" in task
    assert "](../05_llm_basics/06_evaluation.md#compare-lora-test-outputs)" in task
    mechanism = read("05_llm_basics/04_finetuning.md")
    assert "](../06_llm_applications/02_finetuning.md#从错误样本确定训练目标与比较基线)" in mechanism


def test_finetuning_and_tool_topics_link_to_their_main_lessons():
    app_topic = read("06_llm_applications/extensions/finetuning_advanced.md")
    methods_topic = read("05_llm_basics/extensions/finetuning_survey.md")
    assert re.search(r"\]\(\.\./\.\./05_llm_basics/extensions/finetuning_survey\.md(?:#[^)]+)?\)", app_topic)
    assert "](../../06_llm_applications/extensions/finetuning_advanced.md)" in methods_topic
    tools_topic = read("06_llm_applications/extensions/agent_advanced.md")
    assert re.search(r"\]\(\.\./04_agent\.md(?:#[^)]+)?\)", tools_topic)


def test_deployment_topic_links_to_saved_measurements_and_quality_evidence():
    topic = "08_llm_engineering/extensions/inference_deployment.md"
    old_entry = read("06_llm_applications/extensions/inference_deployment.md")
    assert f"](../../{topic})" in old_entry
    text = read(topic)
    assert "python -m projects.prompt_comparison.workstation" in text
    for target in (
        "../../../projects/image_text_retrieval/WORKSTATION_INT8.md",
        "../../../projects/image_text_retrieval/CAPTION_REVIEW.md",
        "../03_cost_optimization.md",
    ):
        assert f"]({target})" in text


def test_runtime_topic_links_to_engineering_formulas():
    conceptual = read("05_llm_basics/extensions/inference_optimization.md")
    assert "](../../08_llm_engineering/01_quantization_distillation.md)" in conceptual
    assert "](../../08_llm_engineering/02_inference_optimization.md)" in conceptual
    assert r"\operatorname{clip}" in read("08_llm_engineering/01_quantization_distillation.md")
    assert "2BLTH_{kv}d_{head}b" in read("08_llm_engineering/02_inference_optimization.md")


def test_training_history_and_prompt_search_have_optional_entrypoints():
    training = read("05_llm_basics/extensions/llm_training_details.md")
    assert "](../../../assets/ch05_scaling_laws.png)" in training
    prompt = read("06_llm_applications/01_prompt_engineering.md")
    assert prompt.index("python -m projects.prompt_comparison.main") < prompt.index(
        "](extensions/prompt_search.md)"
    )


def test_signal_estimation_and_decomposition_link_to_math_topics():
    estimation = read("01_dsp/07_signal_estimation.md")
    decomposition = read("01_dsp/08_matrix_decomposition.md")
    assert "](extensions/estimation_bounds.md)" in estimation
    assert re.search(r"\]\(extensions/subspace_frequency_estimation\.md(?:#[^)]+)?\)", decomposition)
    assert r"\mathbf Q_w^{\mathsf H}" in read("01_dsp/extensions/subspace_frequency_estimation.md")


def test_dsp_links_to_the_detection_and_positional_encoding_examples():
    assert "](06_signal_detection.md#_3-匹配滤波器-matched-filter)" in read("01_dsp/03_filters.md")
    assert "](../04_transformer/03_positional_encoding.md#正弦位置编码)" in read(
        "01_dsp/02_fourier.md"
    )


def test_graph_and_vector_topics_link_to_their_prerequisites():
    graph = read("04_transformer/extensions/graph_theory_basics.md")
    vectors = read("04_transformer/extensions/vector_space_basics.md")
    assert "](../../02_optimization/extensions/tree_data_structures.md)" in graph
    assert "](../../appendix/A_math_reference.md)" in vectors


def test_tree_path_topic_links_to_the_training_lesson_and_script():
    topic = read("02_optimization/extensions/tree_data_structures.md")
    assert "](../07_decision_trees_random_forest.md)" in topic
    assert "](../../../code/ch02_optimization/decision_tree_random_forest.py)" in topic
    assert "O(d²)" in topic


def test_queueing_model_formula_includes_the_stability_condition():
    model = read("02_optimization/extensions/operations_research_basics.md")
    serving = read("08_llm_engineering/extensions/operations_research_serving.md")
    for term in ("M/M/1", "泊松", "指数分布", r"\lambda<\mu", r"W=\frac1{\mu-\lambda}"):
        assert term in model
    assert r"q_{\mathrm{sat}}" in serving
    assert "](../04_evaluation_benchmark.md)" in serving


def test_operations_topics_link_the_model_and_serving_protocol():
    model = read("02_optimization/extensions/operations_research_basics.md")
    serving = read("08_llm_engineering/extensions/operations_research_serving.md")
    assert r"P(s'\mid s,a)" in model and r"0\leq\gamma<1" in model
    assert "](../../08_llm_engineering/extensions/operations_research_serving.md)" in model
    assert "](../../02_optimization/extensions/operations_research_basics.md)" in serving
    assert "](../03_cost_optimization.md)" in serving


def test_multimodal_case_studies_link_to_results_and_evaluation_protocols():
    cases = read("07_multimodal_llm/06_case_studies.md")
    for target in (
        "extensions/multimodal_applications_advanced.md#文档、图表与多语言任务的迁移练习",
        "../../projects/audio_event_detection/REAL_AUDIO_RESULTS.md",
        "../../projects/audio_event_detection/REAL_ENCODER_COMPARISON.md",
        "../../projects/image_text_retrieval/COCO_RETRIEVAL.md",
        "../../projects/image_text_retrieval/REAL_ALIGNMENT.md",
        "../../projects/image_text_retrieval/CAPTION_QUALITY.md",
    ):
        assert f"]({target})" in cases
    assert "make run-project-alignment-training" in cases


def test_prompt_explanation_links_to_saved_logs_and_lora_comparison():
    prompt = read("06_llm_applications/01_prompt_engineering.md")
    assert "](../../projects/prompt_comparison/reference_results.json)" in prompt
    assert "](../05_llm_basics/06_evaluation.md#compare-lora-test-outputs)" in prompt


def test_projector_training_command_stays_in_its_own_exercise():
    lesson = read("07_multimodal_llm/01_vision_language.md")
    baseline, training = lesson.split('id="用-64-个投影参数把配对监督变成匹配变化"', 1)
    command = "python -m projects.image_text_retrieval.alignment_training"
    assert command not in baseline and command in training


def test_training_topic_forwarders_follow_the_actual_experiment():
    text = read("05_llm_basics/01_pretraining.md")
    main, optional = text.split('id="选读-规模规律与训练路线"', 1)
    assert 'id="tiny-attention-lm"' in main
    assert 'id="scaling-laws-规模与训练损失的经验关系"' in optional
    assert 'id="gpt-系列演化-作为训练路线案例"' in optional
    assert "](extensions/llm_training_details.md)" in optional


def test_evaluation_topic_exposes_scoring_fields_and_links_to_runtime_measurement():
    main = read("05_llm_basics/06_evaluation.md")
    topic = read("05_llm_basics/extensions/evaluation_survey.md")
    assert "](extensions/evaluation_survey.md#常见评测类型)" in main
    assert "](../../projects/prompt_comparison/lora_results.json)" in main
    for field in ("sample_id", "group_id", "raw_output", "scorer_version", "error_type"):
        assert field in topic
    assert "7/18" in topic and "18/20" in topic
    assert "](../../08_llm_engineering/04_evaluation_benchmark.md)" in topic
    runtime = read("08_llm_engineering/04_evaluation_benchmark.md")
    assert "](../05_llm_basics/06_evaluation.md)" in runtime


def test_information_theory_is_linked_as_optional_reading():
    home = read("05_llm_basics/README.md")
    _, optional = home.split('id="专题阅读"', 1)
    assert "](extensions/information_theory_basics.md)" in optional


def test_optimizer_and_training_topics_keep_their_calculations_and_handoffs():
    optimization = read("02_optimization/extensions/advanced_optimization.md")
    training = read("05_llm_basics/extensions/llm_training_details.md")
    assert "5/3" in optimization
    assert r"B_{\mathrm{global}}=N_{\mathrm{DP}}\,b\,K" in training
    assert "](../../02_optimization/extensions/advanced_optimization.md#e2-7-分布式训练的优化边界)" in training
    assert "](../../05_llm_basics/extensions/llm_training_details.md#保存训练配置与恢复状态)" in optimization


def test_multimodal_training_links_the_model_interface_and_training_report():
    topic = read("07_multimodal_llm/extensions/multimodal_training_details.md")
    assert "](../03_multimodal_architecture.md)" in topic
    assert "](../../../projects/image_text_retrieval/REAL_ALIGNMENT.md)" in topic


def test_budget_figure_has_one_primary_location():
    alignment = read("07_multimodal_llm/01_vision_language.md")
    architecture = read("07_multimodal_llm/03_multimodal_architecture.md")
    geometry = read("07_multimodal_llm/04_high_resolution.md")
    figure = "ch07_qwen_vl_analysis.png"
    assert figure not in architecture
    assert f"](../../assets/{figure})" in geometry
    assert "](04_high_resolution.md)" in architecture
    assert "](03_multimodal_architecture.md)" in alignment


def test_application_lesson_links_to_workflow_and_defers_the_retrieval_exercise():
    text = read("06_llm_applications/05_system_design.md")
    first_read, optional = text.split('id="用同一检索任务固定输入与输出"', 1)
    assert "data/generated/ch06/order_workflow.json" in first_read
    command = "python -m projects.image_text_retrieval.main"
    assert command not in first_read and command in optional
    for path in (
        "01_prompt_engineering.md", "02_finetuning.md", "03_rag.md", "04_agent.md",
        "../05_llm_basics/03_model_families.md", "../08_llm_engineering/04_evaluation_benchmark.md",
    ):
        assert f"]({path})" in first_read
    assert "](../../code/ch06_llm_applications/system_design_demo.py)" in optional


def test_rag_lesson_links_to_the_demo_and_system_design():
    lesson = read("06_llm_applications/03_rag.md")
    assert "](../../code/ch06_llm_applications/rag_demo.py)" in lesson
    assert "](05_system_design.md#根据已有错误决定增加哪个组件)" in lesson


def test_vision_alignment_links_to_task_metrics_and_retrieval_failures():
    lesson = read("07_multimodal_llm/01_vision_language.md")
    assert "](05_applications.md#按描述、问答和排序输出选择评价指标)" in lesson
    assert "](06_case_studies.md#图文检索-从错误排名判断缺失了什么)" in lesson


def test_cost_lesson_links_to_quality_checks_and_the_calculator():
    text = read("08_llm_engineering/03_cost_optimization.md")
    assert "](04_evaluation_benchmark.md)" in text
    assert "](../../code/ch08_llm_engineering/cost_calculator.py)" in text
    assert "python code/ch08_llm_engineering/cost_calculator.py" in text


def test_training_topic_links_to_the_prediction_objective_and_data_pipeline():
    topic = read("05_llm_basics/extensions/llm_training_details.md")
    assert "](../01_pretraining.md#用右移一位的文本构造预测目标)" in topic
    assert "](../02_training_data.md#清洗管线)" in topic


def test_engineering_baseline_links_to_both_saved_multimodal_comparisons():
    routes = read("08_llm_engineering/04_evaluation_benchmark.md")
    for anchor in ("clip-input-budget-resources", "generation-budget-resources"):
        assert f"](06_edge_multimodal_deployment.md#{anchor})" in routes


def test_multimodal_deployment_links_offline_generation_and_quality_evidence():
    lesson = read("08_llm_engineering/06_edge_multimodal_deployment.md")
    assert "python -m projects.image_text_retrieval.generation_budget" in lesson
    for target in (
        "../../projects/image_text_retrieval/GENERATION_BUDGET_RESULTS.md",
        "../../projects/image_text_retrieval/AUTOMATIC_CAPTION_CHECKS.md",
        "04_evaluation_benchmark.md#baseline-reference-truth",
        "../07_multimodal_llm/04_high_resolution.md#generation-budget-case",
    ):
        assert f"]({target})" in lesson
    budget = read("07_multimodal_llm/04_high_resolution.md")
    assert "](../08_llm_engineering/06_edge_multimodal_deployment.md#generation-budget-resources)" in budget


def test_generation_evaluation_links_to_the_measured_budget_and_replay():
    lesson = read("07_multimodal_llm/05_applications.md")
    for target in (
        "04_high_resolution.md#generation-budget-case",
        "../08_llm_engineering/06_edge_multimodal_deployment.md#generation-budget-resources",
        "../../projects/image_text_retrieval/CAPTION_QUALITY.md#用旧描述演练对象词匹配",
        "../../projects/image_text_retrieval/CAPTION_REVIEW_RESULTS.md",
        "README.md#independent-evaluation",
    ):
        assert f"]({target})" in lesson


def test_svd_lesson_displays_threshold_comparison_before_the_code():
    lesson = read("01_dsp/08_matrix_decomposition.md")
    figure = "public/diagrams/ch01-svd-spike-threshold.svg"
    assert lesson.index(f"](../{figure})") < lesson.index("```python")
    assert (DOCS / figure).is_file()


def test_transformer_block_shows_both_norm_orders_and_links_the_vocab_head():
    architecture = read("04_transformer/04_architecture.md")
    for formula in (
        r"H=X+\operatorname{Attn}(\operatorname{Norm}_1(X))",
        r"H=\operatorname{Norm}_1(X+\operatorname{Attn}(X))",
        r"Y=H+\operatorname{FFN}(\operatorname{Norm}_2(H))",
        r"Y=\operatorname{Norm}_2(H+\operatorname{FFN}(H))",
    ):
        assert formula in architecture
    handoff = architecture.split('id="representation-to-token"', 1)[1]
    assert "](../05_llm_basics/01_pretraining.md#prefix-hidden-to-vocabulary)" in handoff
