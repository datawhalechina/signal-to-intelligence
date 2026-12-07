"""Check notation, dimensions and reference links across chapters 4–7."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


def read_doc(relative_path):
    return (DOCS / relative_path).read_text(encoding="utf-8")


def test_attention_and_normalization_formulas_match_the_reference():
    attention = read_doc("04_transformer/01_attention.md")
    architecture = read_doc("04_transformer/04_architecture.md")
    reference = read_doc("appendix/A_math_reference.md")
    assert r"\mathbf Q,\mathbf K\in\mathbb R^{n\times d_k}" in attention
    assert r"\mathbf O=\mathbf A\mathbf V\in\mathbb R^{n\times d_v}" in attention
    assert r"\operatorname{softmax}_{\text{key}}" in attention
    assert r"\operatorname{softmax}_{\text{key}}" in reference
    assert r"\sqrt{\sigma^2+\epsilon}" in architecture
    assert r"\sqrt{\sigma^2+\epsilon}" in reference


def test_multihead_parameter_count_and_permutation_scope():
    multihead = read_doc("04_transformer/02_multihead.md")
    position = read_doc("04_transformer/03_positional_encoding.md")
    assert any(all(term in line for term in (r"d_k=d_v=d/h", r"4d^2"))
               for line in multihead.splitlines())
    assert any(all(term in line for term in ("Permutation Equivariance", "置换等变性", "Mask"))
               for line in position.splitlines())


def test_information_theory_gives_differential_entropy_and_log_ratio_for_kl():
    theory = read_doc("05_llm_basics/extensions/information_theory_basics.md")
    assert r"h(X) = -\int p(x) \log p(x) dx" in theory
    assert r"\mathbb E_P\left[-\log\frac{Q(X)}{P(X)}\right]" in theory


def test_lora_update_states_the_rank_dependent_scale():
    lesson = read_doc("05_llm_basics/04_finetuning.md")
    update = r"\Delta\mathbf W=\frac{\alpha}{r}\mathbf B\mathbf A"
    assert update.replace(" ", "") in re.sub(r"\s+", "", lesson)


def test_contrastive_learning_uses_both_directions_and_links_to_multi_positive_targets():
    chapter = read_doc("07_multimodal_llm/01_vision_language.md")
    details = read_doc("07_multimodal_llm/extensions/multimodal_training_details.md")
    theory = read_doc("05_llm_basics/extensions/information_theory_basics.md")

    assert r"L_{\mathrm{contrastive}}" in chapter
    assert r"L_{I\to T}+L_{T\to I}" in chapter
    assert r"\mathbf v_i=\frac{f_I" in chapter
    assert r"q^r_{ij}" in details and r"q^c_{ij}" in details
    assert re.search(r"\]\(\.\./01_vision_language\.md(?:#[^)]+)?\)", details)
    assert re.search(r"\]\(\.\./\.\./07_multimodal_llm/01_vision_language\.md(?:#[^)]+)?\)", theory)


def test_reading_paths_use_all_three_encoder_decoder_architecture_names():
    names = ("Encoder-only", "Encoder–Decoder", "Decoder-only")
    for page in ("04_transformer/04_architecture.md", "05_llm_basics/03_model_families.md",
                 "appendix/G_glossary.md"):
        text = read_doc(page).replace("–", "-").replace("—", "-")
        assert all(name.replace("–", "-") in text for name in names), page
