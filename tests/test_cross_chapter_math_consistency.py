"""Cross-chapter guards for notation, formulas, and stated assumptions."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def read_doc(relative_path):
    return DOCS.joinpath(relative_path).read_text(encoding="utf-8")


def test_transformer_formulas_match_the_authoritative_reference():
    attention = read_doc("04_transformer/01_attention.md")
    architecture = read_doc("04_transformer/04_architecture.md")
    multihead = read_doc("04_transformer/02_multihead.md")
    position = read_doc("04_transformer/03_positional_encoding.md")

    assert r"\mathbf Q,\mathbf K\in\mathbb R^{n\times d_k}" in attention
    assert r"\operatorname{softmax}_{\text{key}}" in attention
    assert r"\mathbf O=\mathbf A\mathbf V\in\mathbb R^{n\times d_v}" in attention

    assert r"\sqrt{\sigma^2+\epsilon}" in architecture
    assert r"\text{LayerNorm}(x) = \gamma \frac{x - \mu}{\sigma} + \beta" not in architecture
    assert "标准多头注意力的 Q/K/V 与输出投影参数量仍约为 $4d^2$" in multihead
    assert "分别测试训练长度内外的距离判断、检索或预测准确率" in position
    assert "Permutation Equivariance（置换等变性）" in position
    assert "Permutation Invariance（置换不变性）" not in position


def test_transformer_explanations_keep_interpretation_boundaries():
    attention = read_doc("04_transformer/01_attention.md")
    vectors = read_doc("04_transformer/extensions/vector_space_basics.md")
    graphs = read_doc("04_transformer/extensions/graph_theory_basics.md")

    assert "不能直接解释为语义更相似或对最终输出更重要" in attention
    assert "不是校准后的事件概率" in attention
    assert "不等同于余弦相似度" in vectors
    assert "不同头的映射不要求正交或独立" in vectors
    assert "对于无向、非负加权图" in graphs


def test_information_theory_keeps_discrete_and_continuous_boundaries():
    theory = read_doc("05_llm_basics/extensions/information_theory_basics.md")

    assert r"h(X) = -\int p(x) \log p(x) dx" in theory
    assert "微分熵依赖坐标和单位，可以为负" in theory
    assert r"\mathbb E_P\left[-\log\frac{Q(X)}{P(X)}\right]" in theory
    assert r"\mathbb E_P\left[\frac{P(x)}{Q(x)}\right]" not in theory
    assert "KL 散度**：分布之间的距离" not in theory
    assert "应该单调下降" not in theory


def test_llm_explanations_avoid_guarantees_and_stale_score_claims():
    pretraining = read_doc("05_llm_basics/01_pretraining.md")
    training = read_doc("05_llm_basics/extensions/llm_training_details.md")
    evaluation = read_doc("05_llm_basics/06_evaluation.md")
    information = read_doc("05_llm_basics/extensions/information_theory_basics.md")

    assert "保证输入输出语义空间一致" not in pretraining
    # Scaling-law assumptions belong with the optional derivation, linked from 5.1.
    assert "extensions/llm_training_details.md" in pretraining
    assert "系数和指数依赖数据、架构与实验范围" in training
    assert "锁定数据集版本、评分脚本和提示模板" in evaluation
    assert "顶级模型也只有 50-80%" not in evaluation
    assert "比人工评估便宜 100 倍" not in evaluation
    assert "下一 token 预测不等于事实验证" in pretraining
    assert "真实的下一个 token 的分布（one-hot 编码）" not in information
    assert "数据生成过程中的真实条件分布，通常未知" in information


def test_contrastive_learning_uses_complete_and_symmetric_objectives():
    chapter = read_doc("07_multimodal_llm/01_vision_language.md")
    details = read_doc("07_multimodal_llm/extensions/multimodal_training_details.md")
    theory = read_doc("05_llm_basics/extensions/information_theory_basics.md")

    assert r"L_{\mathrm{contrastive}}" in chapter
    assert r"L_{I\to T}+L_{T\to I}" in chapter
    assert "../../07_multimodal_llm/01_vision_language.md" in theory
    assert "不将对比损失直接当作互信息数值" in theory
    # Normalization and one-positive mechanics live in 7.1; the topic adds targets.
    assert r"\mathbf v_i=\frac{f_I" in chapter
    assert r"q^r_{ij}" in details and r"q^c_{ij}" in details
    assert "../01_vision_language.md" in details

    assert "**梯度爆炸：** 小" not in chapter
    assert "**梯度消失：** 大" not in chapter
    assert "**典型值：** $\tau = 0.07$" not in chapter


def test_target_chapters_follow_the_representation_term_convention():
    chapter_roots = [
        DOCS / "04_transformer",
        DOCS / "05_llm_basics",
        DOCS / "07_multimodal_llm",
    ]
    for chapter_root in chapter_roots:
        for path in chapter_root.rglob("*.md"):
            assert "表征" not in path.read_text(encoding="utf-8"), path


def test_encoder_decoder_roles_and_architecture_names_stay_distinct():
    architecture = read_doc("04_transformer/04_architecture.md")
    model_families = read_doc("05_llm_basics/03_model_families.md")
    glossary = read_doc("appendix/G_glossary.md")
    rag_demo = (ROOT / "code/ch06_llm_applications/rag_demo.py").read_text(
        encoding="utf-8"
    )
    multimodal_diagrams = (
        ROOT / "code/ch07_multimodal_llm/explainer_diagrams.py"
    ).read_text(encoding="utf-8")

    for content in (architecture, model_families, glossary):
        assert "Encoder-Decoder" not in content
        assert "Encoder–Decoder" in content

    assert "它由编码器和解码器组成" not in rag_demo
    assert "并非所有模型都同时具有独立编码器和解码器" in rag_demo
    assert '"LLM Decoder"' not in multimodal_diagrams
    assert '"语言模型"' in multimodal_diagrams
    assert "Transformer Decoder 模块、tokenizer 的文本解码" in glossary
