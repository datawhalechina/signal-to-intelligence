"""Guard formulas and their conditions in the DSP-to-Transformer lessons."""

from pathlib import Path
import re


DOCS = Path(__file__).resolve().parents[2] / "docs"


def read_doc(relative_path):
    return (DOCS / relative_path).read_text(encoding="utf-8")


def test_sampling_and_white_noise_keep_their_assumptions():
    fourier = read_doc("01_dsp/02_fourier.md")
    random_signals = read_doc("01_dsp/05_random_signals.md")
    assert r"f_s>2f_{\max}" in fourier
    assert any(all(term in line for term in ("联合高斯", "不相关", "独立"))
               for line in random_signals.splitlines())


def test_covariance_is_centered_and_sample_normalization_is_explicit():
    decomposition = read_doc("01_dsp/08_matrix_decomposition.md")
    assert r"(\mathbf x-\boldsymbol\mu)(\mathbf x-\boldsymbol\mu)^{\mathsf H}" in decomposition
    assert r"\frac1{N-1}" in decomposition


def test_detection_formula_and_optimality_are_conditioned():
    detection = read_doc("01_dsp/06_signal_detection.md")
    assert any(all(term in line for term in ("Neyman", "简单假设", "虚警"))
               for line in detection.splitlines())
    assert r"s^*[N-1-n]" in detection
    assert r"Q^{-1}(P_{fa})-\sqrt{\operatorname{SNR}_{\mathrm{out}}}" in detection


def test_estimation_states_rank_and_regular_conditions():
    estimation = read_doc("01_dsp/07_signal_estimation.md")
    assert "满列秩" in estimation and r"\mathbf X^+\mathbf y" in estimation
    assert "可辨识" in estimation and "](extensions/estimation_bounds.md)" in estimation
    bounds = read_doc("01_dsp/extensions/estimation_bounds.md")
    assert "正则" in bounds and r"\mathbf I(\boldsymbol\theta)" in bounds


def test_lti_stability_condition_and_convolution_bridge_are_documented():
    systems = read_doc("01_dsp/extensions/linear_systems.md")
    filters = read_doc("01_dsp/03_filters.md")
    assert any(all(term in line for term in ("因果", "有理", "极点", "单位圆"))
               for line in systems.splitlines())
    assert "FIR" in filters and "绝对可和" in filters and "互相关" in filters


def test_convex_duality_reference_keeps_its_constraint_qualification():
    convexity = read_doc("02_optimization/extensions/convex_analysis.md")
    assert any("Slater" in line and "凸问题" in line for line in convexity.splitlines())


def test_tree_bound_and_markov_transition_are_explicit():
    trees = read_doc("02_optimization/extensions/tree_data_structures.md")
    assert re.search(r"树高[^\n]*\$h\$[^\n]*2\^\{h\+1\}-1", trees)
    operations = read_doc("02_optimization/extensions/operations_research_basics.md")
    assert r"P(s'\mid s,a)" in operations
