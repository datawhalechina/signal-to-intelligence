"""Keep learner instructions concrete without banning necessary conditions."""
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / 'docs'


def read(path):
    return (DOCS / path).read_text(encoding='utf-8')


def test_training_topic_links_objective_and_explains_packing_checks():
    topic = read('05_llm_basics/extensions/llm_training_details.md')
    assert '../01_pretraining.md#用右移一位的文本构造预测目标' in topic
    assert '../02_training_data.md#清洗管线' in topic
    assert 'L=-\\sum' not in topic
    for term in ('attention mask', 'loss mask', '有效 token 数', '优化器与调度器状态'):
        assert term in topic
    assert '{#与后续训练阶段的边界}' in topic


def test_reviewed_topics_omit_editing_history():
    paths = (
        '03_deep_learning_fast/extensions/deep_learning_theory.md',
        '04_transformer/extensions/vector_space_basics.md',
        '05_llm_basics/extensions/evaluation_survey.md',
        '05_llm_basics/extensions/finetuning_survey.md',
        '07_multimodal_llm/extensions/multimodal_training_details.md',
    )
    for path in paths:
        prose = read(path)
        for phrase in ('不再重复', '本专题不重复', '这里不再次', '这里不再单独', '7.1 主讲'):
            assert phrase not in prose, (path, phrase)


def test_wording_cleanup_preserves_evidence_and_split_conditions():
    generation = read('07_multimodal_llm/04_applications.md')
    training = read('07_multimodal_llm/extensions/multimodal_training_details.md')
    assert 'CAPTION_REVIEW_RESULTS.md' in generation
    assert '未抽查事实保留未验证状态' in generation
    project = DOCS.parent / 'projects/image_text_retrieval'
    assert '完全独立的人工复核仍待完成' in (project / 'CAPTION_REVIEW.md').read_text()
    assert 'CIDEr 等参考指标需另接固定评分器' in (project / 'CAPTION_GENERATION.md').read_text()
    assert '测试图库不用来挑训练超参数' in training
    assert '不能继续用单位阵作为标签' in training


def test_chapter_entry_teaches_tasks_instead_of_reporting_build_progress():
    home = read('07_multimodal_llm/README.md')
    for phrase in ('尚未进入Notebook', '新增 `alignment_training`', '特征和分数经离线复跑核对一致'):
        assert phrase not in home
    assert 'COCO_RESULTS.md' in home and 'qwen-generation-budget' in home
    assert '随机向量的相似度计算，未读取图像或训练模型' in home


def test_positive_explanations_keep_mechanisms_and_measurements():
    architecture = read('04_transformer/04_architecture.md')
    sequence = read('03_deep_learning_fast/05_sequence_models_and_1d_signals.md')
    quantization = read('08_llm_engineering/01_quantization_distillation.md')
    assert '增量的大小和方向由当前参数与输入决定' in architecture
    assert '结构范式' not in architecture
    assert '本节比较了三种处理序列的方式' in sequence
    assert '分数矩阵随序列长度二次增长' in sequence
    assert '1528 MiB 增至 1801 MiB' in quantization
    assert '匿名区域的具体组成尚未分解' in quantization


def test_peft_explains_memory_components_and_lora_task_result():
    topic = read('05_llm_basics/extensions/finetuning_survey.md')
    for phrase in ('激活', '梯度', '优化器状态', '临时缓冲区', '峰值内存'):
        assert phrase in topic
    lora = read('05_llm_basics/04_finetuning.md')
    assert '13/16变为12/16' in lora
    assert '通过了参数更新和保存重载检查，测试任务效果却下降' in lora


def test_prose_cleanup_retains_formula_example_and_tool_permissions():
    grpo = read('05_llm_basics/05_rl_alignment.md')
    agent = read('06_llm_applications/extensions/agent_advanced.md')
    assert '目标函数算例' in grpo
    assert '不执行模型采样或参数更新' in grpo
    for phrase in ('操作权限', '取得用户确认', '重新检查授权与确认', '幂等键', '敏感参数'):
        assert phrase in agent


def test_foundation_bridges_name_operations_and_evidence():
    overview = read('00_introduction/03_overview.md')
    decomposition = read('01_dsp/08_matrix_decomposition.md')
    assert '同步使用时间标记，配准使用几何观测' in overview
    assert '重构误差和下游任务指标' in decomposition
    filters = read('01_dsp/03_filters.md')
    assert '不能整体视为一个 LTI 滤波器' in filters


def test_architecture_and_optimizer_conditions_survive_positive_wording():
    architecture = read('04_transformer/04_architecture.md')
    optimizers = read('02_optimization/02_adaptive_optimizers.md')
    assert 'Pre-LN把归一化放在子层之前' in architecture
    assert 'Post-LN放在残差相加之后' in architecture
    assert '这里的“Decoder”指因果生成结构' in architecture
    assert '实验省略 FFN 和归一化' in architecture
    assert '另划验证集，选定后再评价测试集' in optimizers


def test_figure_caption_and_body_keep_distinct_jobs_and_numeric_evidence():
    prompt = read('06_llm_applications/01_prompt_engineering.md')
    caption = next(line for line in prompt.splitlines() if line.startswith('*图6.1：'))
    assert '左侧' in caption and '右侧' in caption and '类别平衡' in caption
    assert '13/16' not in caption
    for value in ('13/16', '11/16', '16/16'):
        assert value in prompt
    training = read('05_llm_basics/README.md')
    caption = next(line for line in training.splitlines() if line.startswith('*章节主图：'))
    assert '实线' in caption and '虚线' in caption
    assert '上排' not in caption


def test_summary_compression_keeps_hardware_and_simulation_scope():
    quantization = read('08_llm_engineering/01_quantization_distillation.md')
    resolution = read('07_multimodal_llm/03_high_resolution.md')
    assert quantization.count('是否加速取决于硬件和内核') == 1
    assert '没有调用 INT8 计算内核' in quantization
    assert '估算位置数量' in resolution
    assert '四组各150次预热后视觉前向，独立图片仍为50张' in resolution
