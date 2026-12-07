"""Validate plotted values and layout without matching complete captions."""

from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def test_temperature_figure_matches_softmax_at_each_labelled_temperature(load_code_module):
    import matplotlib.pyplot as plt

    module = load_code_module("code/ch07_multimodal_llm/architecture_diagrams.py")
    figure = module.build_temperature_figure()
    try:
        temperatures = (0.07, 0.5, 10.0)
        assert len(figure.axes) == len(temperatures)
        similarities = np.array([.90, .35, .25, .20, .30])
        peaks = []
        for axis, tau in zip(figure.axes, temperatures, strict=True):
            label = re.search(r"τ\s*=\s*([0-9.]+)", axis.get_title())
            assert label and float(label[1]) == tau
            weights = np.exp((similarities - similarities.max()) / tau)
            probabilities = [bar.get_height() for bar in axis.patches]
            np.testing.assert_allclose(probabilities, weights / weights.sum(), atol=1e-12)
            peaks.append(max(probabilities))
        assert peaks[0] > peaks[1] > peaks[2]
    finally:
        plt.close(figure)


def test_fusion_panels_have_distinct_notes_and_late_fusion_combines_scores(load_code_module):
    import matplotlib.pyplot as plt

    module = load_code_module("code/ch07_multimodal_llm/explainer_diagrams.py")
    figure = module.build_fusion_strategies_figure()
    try:
        assert len(figure.axes) == 3
        notes = []
        for axis in figure.axes:
            note, = (text.get_text().strip() for text in axis.texts if text.get_bbox_patch())
            assert note
            notes.append(note)
        assert len(set(notes)) == 3
        late = [text.get_text() for text in figure.axes[1].texts if not text.get_bbox_patch()]
        assert sum("分类" in label for label in late) == 2
        assert sum(label.strip() == "类别分数" for label in late) == 2
        assert any("分数" in label and "组合" in label for label in late)
    finally:
        plt.close(figure)


def test_resize_annotations_match_the_drawn_rectangles(load_code_module):
    import matplotlib.pyplot as plt

    module = load_code_module("code/ch07_multimodal_llm/explainer_diagrams.py")
    figure = module.build_dynamic_resolution_figure()
    try:
        assert len(figure.axes) == 6
        for original, resized in zip(figure.axes[:3], figure.axes[3:], strict=True):
            source, = original.patches
            target, = resized.patches
            ow, oh = source.get_width(), source.get_height()
            width, height = target.get_width(), target.get_height()
            assert max(width, height) == min(max(ow, oh), 1024)
            assert width * oh == height * ow
            dimensions = f"{width}×{height}"
            assert dimensions in resized.get_title()
            label, = (text for text in resized.texts if text.get_text() == dimensions)
            assert label.get_rotation() == (90 if width < height else 0)
    finally:
        plt.close(figure)


def test_multimodal_figure_scripts_declare_cjk_and_latin_font_fallbacks():
    for path in (ROOT / "code/ch07_multimodal_llm").glob("*.py"):
        if path.name in ("__init__.py", "clip_alignment_demo.py", "gen_case_studies_chart.py"):
            continue
        source = path.read_text(encoding="utf-8")
        assert "Noto Sans CJK" in source and "DejaVu Sans" in source, path
