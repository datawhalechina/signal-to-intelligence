"""Guardrails for the authoritative math reference and prerequisite map."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
APPENDIX = ROOT / "docs" / "appendix"


def read_reference(name):
    return APPENDIX.joinpath(name).read_text(encoding="utf-8")


def test_math_reference_uses_dimensionally_explicit_core_formulas():
    reference = read_reference("A_math_reference.md")

    assert r"\operatorname{atan2}(b,a)" in reference
    assert r"\mathbf{J}_{\mathbf{y}\leftarrow\mathbf{x}}^{\mathsf T}" in reference
    assert r"\widehat{\mathbf{m}}_t" in reference
    assert r"\widehat{\mathbf{v}}_t" in reference
    assert r"\mathbf{g}_t^{\odot 2}" in reference
    assert r"\sum_{i,j} |A_{ij}|^2" in reference
    assert r"\mathbf Q=\mathbf X\mathbf W_Q\in\mathbb R^{n\times d_k}" in reference
    assert r"\operatorname{softmax}_{\text{key}}" in reference
    assert r"p_\theta(x_{1:T})=\prod_{t=1}^T" in reference
    assert r"\Delta\mathbf W=\frac{\alpha}{r}\mathbf B\mathbf A" in reference
    assert r"L_{\mathrm{contrastive}}=\frac12" in reference

    assert r"\arctan(b/a)" not in reference
    assert r"\frac{m_t}{\sqrt{v_t} + \epsilon}" not in reference


def test_math_reference_covers_the_tutorial_concept_path():
    sections = {int(n) for n in re.findall(r"(?m)^## A\.(\d+)\s", read_reference("A_math_reference.md"))}
    assert set(range(4, 11)) <= sections


def test_prerequisite_map_points_to_the_main_reference_and_offers_different_log_bases():
    reference = read_reference("A_math_reference.md")
    table = reference.split("## 各章需要哪些数学基础", 1)[1].split("\n## ", 1)[0]
    linked_sections = {int(n) for n in re.findall(r"\]\(#a-(\d+)-[^)]+\)", table)}
    assert set(range(4, 11)) <= linked_sections
    assert r"h \sim \epsilon^{1/3}" in reference
    assert r"\exp(L_{\mathrm{NLL}})" in reference and r"2^{L_{\mathrm{NLL}}}" in reference


def test_retired_math_page_keeps_its_site_redirect():
    assert not (APPENDIX / "D_math_quick_reference.md").exists()
    config = (APPENDIX.parent / ".vitepress/config.mts").read_text(encoding="utf-8")
    redirect = config.split("'D_math_quick_reference.html'", 1)[1].split("for (const", 1)[0]
    assert 'location.replace("./A_math_reference.html" + location.search' in redirect
    assert 'location.hash || "#各章需要哪些数学基础"' in redirect
    assert 'id="d-1-章节前置总览"' in read_reference("A_math_reference.md")


def test_transfer_formulas_keep_scaling_units_and_primary_examples():
    reference = read_reference('A_math_reference.md')
    for anchor in ('map-l2-reference', 'lms-ema-reference', 'sensor-fusion-reference',
                   'patch-invertibility-reference', 'probability-scoring-reference'):
        assert f'id="{anchor}"' in reference
    assert r'\lambda_{\mathrm{mean}}=\sigma^2/(N\tau^2)' in reference
    assert r'\mathbf w_{t+1}=\mathbf w_t+2\eta e_t\mathbf x_t' in reference
    assert r"\operatorname{Var}(\widehat T)=\frac1{\sum_j r_j^{-1}}" in reference
    assert r"L_{\mathrm{Brier}}=\frac1N\sum_i(p_i-y_i)^2" in reference
    assert r"L_{\mathrm{NLL}}=-\frac1N\sum_i\big[y_i\ln p_i+(1-y_i)\ln(1-p_i)\big]" in reference
    for marker in ('#map-regularization', '#lms-update', '#sensor-fusion-and-attention',
                   '#sampling-and-patches', '#probability-calibration'):
        assert marker in reference


def test_linear_patch_projection_needs_rank_not_just_output_width():
    reference = read_reference('A_math_reference.md')
    assert r'\operatorname{rank}(\mathbf W)=P^2C' in reference
    assert r"d\ge P^2C" in reference and "条件数" in reference
