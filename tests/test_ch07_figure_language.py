"""Chinese explanations retain model/metric identifiers and numeric settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_architecture_figures_use_chinese_titles_and_observable_temperature_effects(load_code_module):
    import matplotlib.pyplot as plt
    module = load_code_module('code/ch07_multimodal_llm/architecture_diagrams.py')
    figure = module.build_temperature_figure()
    assert '温度' in figure._suptitle.get_text()
    assert [ax.get_title().split('（')[0] for ax in figure.axes] == ['τ = 0.07', 'τ = 0.5', 'τ = 10.0']
    assert all(ax.get_xticklabels()[0].get_text() == '正样本' for ax in figure.axes)
    assert all('梯度' not in text.get_text() for ax in figure.axes for text in ax.texts)
    assert all(abs(sum(bar.get_height() for bar in ax.patches) - 1) < 1e-12 for ax in figure.axes)
    plt.close(figure)


def test_fusion_panels_keep_their_own_explanation(load_code_module):
    import matplotlib.pyplot as plt
    module = load_code_module('code/ch07_multimodal_llm/explainer_diagrams.py')
    figure = module.build_fusion_strategies_figure()
    notes = [next(t.get_text() for t in ax.texts if t.get_position() == (0.1, 0.2))
             if i < 2 else next(t.get_text() for t in ax.texts if t.get_position() == (0.1, 0.1))
             for i, ax in enumerate(figure.axes)]
    assert len(set(notes)) == 3
    assert '较早' in notes[0] and '先各自预测' in notes[1] and '多个层次' in notes[2]
    late = [text.get_text() for text in figure.axes[1].texts]
    assert late.count('类别分数') == 2
    assert late.count('编码器\n＋分类头') == 2
    assert '分数加权\n／决策组合' in late
    assert '图像特征' not in late and '后期拼接\n／投影' not in late
    plt.close(figure)


def test_generation_does_not_require_rerunning_real_models():
    source = (ROOT / 'projects/audio_event_detection/real_report.py').read_text()
    assert 'json.loads(report_path.read_text' in source
    assert 'from_pretrained' not in source
    assert '冻结的 CLAP' in source
    assert '预测类别' in source and '真实类别' in source


def test_tall_image_annotation_matches_actual_resize(load_code_module):
    import matplotlib.pyplot as plt
    module = load_code_module('code/ch07_multimodal_llm/explainer_diagrams.py')
    figure = module.build_dynamic_resolution_figure()
    axis = figure.axes[-1]
    assert '256×1024' in axis.get_title()
    dimensions = next(t for t in axis.texts if t.get_text() == '256×1024')
    assert dimensions.get_rotation() == 90
    plt.close(figure)


def test_chinese_font_list_includes_cjk_collection_default_face():
    for path in (ROOT / 'code/ch07_multimodal_llm').glob('*.py'):
        if path.name in ('__init__.py', 'clip_alignment_demo.py', 'gen_case_studies_chart.py'):
            continue
        source = path.read_text()
        assert 'Noto Sans CJK JP' in source
        assert 'DejaVu Sans' in source
