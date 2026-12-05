"""Offline chapter-seven tasks use real callable interfaces and matching reports."""
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs/07_multimodal_llm'


def example(filename, marker):
    path = DOCS / filename
    blocks = re.findall(r'```python\n(.*?)```', path.read_text(), re.DOTALL)
    code = next(block for block in blocks if marker in block)
    scope = {}
    exec(compile(code, str(path), 'exec'), scope)
    return scope


def test_patch_example_matches_unpadded_implementation(load_code_module):
    scope = example('01_vision_language.md', 'patch_results = {}')
    assert scope['patch_results'][16]['num_patches'] == 196
    assert scope['patch_results'][32]['num_patches'] == 49
    for result in scope['patch_results'].values():
        assert result['embeddings'].shape == (result['num_patches'], 32)
    vit = load_code_module('code/ch07_multimodal_llm/vit_patches.py')
    assert vit.run_experiment(img_size=225, patch_size=16, d_model=8)['num_patches'] == 196
    assert '不足一块时先补边' in (DOCS / '01_vision_language.md').read_text()


def test_audio_window_example_keeps_waveform_and_hop_fixed():
    scope = example('02_signal_language_alignment.md', 'window_results = {}')
    record = scope['record']
    assert record.sample_rate == 8000
    for frame_size, result in scope['window_results'].items():
        assert result.shape == (frame_size // 2 + 1, 1 + (record.waveform.size - frame_size) // 128)
    assert 'outputs/metrics.json' in (DOCS / '02_signal_language_alignment.md').read_text()


def test_budget_example_and_nondefault_patch_size_are_consistent(load_code_module):
    scope = example('03_high_resolution.md', 'budget_results = {}')
    assert scope['budget_results'][144] == {'resolution': (192, 192), 'grid': (12, 12)}
    assert scope['budget_results'][576] == {'resolution': (384, 384), 'grid': (24, 24)}
    module = load_code_module('code/ch07_multimodal_llm/high_resolution_processing.py')
    result = module.run_experiment(image_size=128, patch_size=32)
    assert result['resized'].shape == (768, 768)
    assert result['methods_info']['Token-budget resize']['resolution'] == (768, 768)


def test_generation_route_runs_saved_signals_without_weights(tmp_path):
    replay = subprocess.run([sys.executable, '-m', 'projects.image_text_retrieval.generation_budget'],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    assert all(str(budget) in replay.stdout for budget in (64, 256, 1024))
    output = tmp_path / 'checks'
    subprocess.run([sys.executable, '-m', 'projects.image_text_retrieval.automatic_caption_checks',
                    '--output-dir', str(output)], cwd=ROOT, capture_output=True, text=True, check=True)
    report = json.loads((output / 'report.json').read_text())
    assert [condition['cap_count'] for condition in report['conditions']] == [4, 6, 6]
    assert report['factual_review_status'] == 'not_reviewed'
    assert 'clip' not in report
    text = (DOCS / '04_applications.md').read_text()
    assert text.index('projects.image_text_retrieval.generation_budget') < text.index('projects.image_text_retrieval.caption_generation')


def test_generation_and_resource_sections_share_one_report():
    input_page = (DOCS / '03_high_resolution.md').read_text()
    resources = (ROOT / 'docs/08_llm_engineering/06_edge_multimodal_deployment.md').read_text()
    assert '同一份 `generation_budget_results.json`' in input_page
    assert '#generation-budget-resources' in input_page
    assert '#generation-budget-case' in resources
    assert 'CLIP 检索与 Qwen 生成分别记录' in input_page


def test_saved_generation_resource_example_matches_report():
    path = ROOT / 'docs/08_llm_engineering/06_edge_multimodal_deployment.md'
    blocks = re.findall(r'```python\n(.*?)```', path.read_text(), re.DOTALL)
    code = next(block for block in blocks if 'budget_rows = []' in block)
    scope = {}
    exec(compile(code, str(path), 'exec'), scope)
    rows = scope['budget_rows']
    assert [row['budget'] for row in rows] == [64, 256, 1024]
    assert [row['visual_positions'] for row in rows] == [(54, 56), (228, 247), (1036, 1080)]
    assert [row['output_tokens_median'] for row in rows] == [27.5, 32, 32]
    assert [row['cap_count'] for row in rows] == [4, 6, 6]
    for row, condition in zip(rows, scope['report']['conditions']):
        assert row['independent_images'] == 10
        assert row['generate_median_seconds'] == condition['summary']['median_seconds']
        assert row['generate_p95_seconds'] == condition['summary']['p95_seconds']
        measured = condition['memory']['measured']
        assert row['peak_allocated_GiB'] * 2**30 == measured['cuda_peak_allocated_bytes']
        assert row['peak_reserved_GiB'] * 2**30 == measured['cuda_peak_reserved_bytes']
    assert scope['checks']['factual_review_status'] == 'not_reviewed'
    assert 'clip' not in scope['checks']
