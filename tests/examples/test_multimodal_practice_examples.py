"""Offline chapter-seven tasks use real callable interfaces and matching reports."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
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


def test_audio_window_example_keeps_waveform_and_hop_fixed():
    scope = example('02_signal_language_alignment.md', 'window_results = {}')
    record = scope['record']
    assert record.sample_rate == 8000
    for frame_size, result in scope['window_results'].items():
        assert result.shape == (frame_size // 2 + 1, 1 + (record.waveform.size - frame_size) // 128)


def test_budget_example_and_nondefault_patch_size_are_consistent(load_code_module):
    scope = example('04_high_resolution.md', 'budget_results = {}')
    assert scope['budget_results'][144] == {'resolution': (192, 192), 'grid': (12, 12)}
    assert scope['budget_results'][576] == {'resolution': (384, 384), 'grid': (24, 24)}
    module = load_code_module('code/ch07_multimodal_llm/high_resolution_processing.py')
    result = module.run_experiment(image_size=128, patch_size=32)
    assert result['resized'].shape == (768, 768)
    assert result['methods_info']['Token-budget resize']['resolution'] == (768, 768)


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
