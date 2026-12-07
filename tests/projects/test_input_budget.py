"""Offline budget protocol tests; no checkpoints or COCO downloads."""

from copy import deepcopy
import numpy as np
import pytest

from projects.image_text_retrieval.input_budget import (
    CONDITIONS, REFERENCE, combine_reports, visual_positions, array_sha, latency_summary, prepare_pixels, read_summary,
)


def test_position_budget_includes_cls_and_does_not_follow_detail_only():
    assert [visual_positions(c['side']) for c in CONDITIONS.values()] == [50, 26, 10, 50]
    for side in (0, -32, 95, True, 96.0):
        with pytest.raises(ValueError): visual_positions(side)


def test_resize_changes_actual_input_shape_and_preserves_baseline():
    torch = pytest.importorskip('torch')
    pixels = torch.arange(3*224*224, dtype=torch.float32).reshape(1, 3, 224, 224)
    before = pixels.clone()
    assert prepare_pixels(pixels, 'native_224') is pixels
    assert prepare_pixels(pixels, 'reduced_96').shape == (1, 3, 96, 96)
    detail = prepare_pixels(pixels, 'detail_96_at_224')
    assert detail.shape == pixels.shape and not torch.equal(detail, pixels)
    assert torch.equal(before, pixels)
    with pytest.raises(ValueError): prepare_pixels(pixels[:, :, :96, :96], 'native_224')


def test_hash_covers_shape_and_latencies_are_finite():
    assert array_sha(np.arange(4)) != array_sha(np.arange(4).reshape(2, 2))
    assert latency_summary([1., 2., 3.])['median_seconds'] == 2
    for bad in ([], [0], [-1], [float('nan')], [float('inf')]):
        with pytest.raises(ValueError): latency_summary(bad)


def test_replay_validates_observed_positions_and_timing():
    report = {'data_kind': 'measured_clip_input_budget', 'conditions': {}}
    for name, cfg in CONDITIONS.items():
        times = [1.]*150
        report['conditions'][name] = dict(observed_positions=visual_positions(cfg['side']),
            independent_images=50, call_seconds=times, latency=latency_summary(times),
            metrics={}, memory_after_measure={})
    assert read_summary(report)['detail_96_at_224']['positions_including_cls'] == 50
    bad = deepcopy(report)
    bad['conditions']['reduced_96']['observed_positions'] = 50
    with pytest.raises(ValueError): read_summary(bad)
    bad = deepcopy(report)
    bad['conditions']['native_224']['latency']['median_seconds'] = 2
    with pytest.raises(ValueError): read_summary(bad)


def test_measured_report_has_matching_identity_and_recomputable_rank_metrics():
    import json
    report = json.loads(REFERENCE.read_text())
    assert set(read_summary(report)) == set(CONDITIONS)
    base = report['conditions']['native_224']
    for name, record in report['conditions'].items():
        assert record['shape_hook_calls'] == 152
        assert record['max_repeated_feature_difference'] == 0
        assert record['text_features_sha256'] == base['text_features_sha256']
        assert record['canonical_pixels_sha256'] == base['canonical_pixels_sha256']
        assert record['implementation_sha256'] == base['implementation_sha256']
        side = CONDITIONS[name]['side']
        assert record['input_shape'] == [3, side, side]
        assert record['input_tensor_bytes_per_image'] == 3*side*side*4
        for direction, ranks in record['first_relevant_ranks'].items():
            ranks = np.asarray(ranks)
            assert len(ranks) == (50 if direction == 'image_to_text' else 250)
            metrics = record['metrics'][direction]
            for k in (1, 5, 10):
                assert metrics[f'recall_at_{k}'] == pytest.approx(np.mean(ranks <= k))
            assert metrics['mrr'] == pytest.approx(np.mean(1/ranks))
            assert metrics['mean_rank'] == pytest.approx(np.mean(ranks))
    control = report['conditions']['detail_96_at_224']
    assert control['pixels_sha256'] != base['pixels_sha256']
    assert control['observed_positions'] == base['observed_positions'] == 50


def test_report_combination_rejects_unpaired_texts_and_missing_conditions(tmp_path):
    import json
    report = json.loads(REFERENCE.read_text())
    paths = []
    for name, record in report['conditions'].items():
        path = tmp_path / f'{name}.json'
        path.write_text(json.dumps(record))
        paths.append(path)
    assert combine_reports(paths)['manifest_sha256'] == report['manifest_sha256']
    with pytest.raises(ValueError): combine_reports(paths[:-1])
    with pytest.raises(ValueError): combine_reports(paths + paths[:1])
    bad = deepcopy(report['conditions']['reduced_96'])
    bad['text_features_sha256'] = 'different'
    paths[2].write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='text_features'): combine_reports(paths)


def test_documentation_does_not_call_encoder_budget_llm_context_or_device_acceptance():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    ch7 = (root/'docs/07_multimodal_llm/04_high_resolution.md').read_text()
    ch8 = (root/'docs/08_llm_engineering/06_edge_multimodal_deployment.md').read_text()
    assert 'id="clip-input-budget"' in ch7
    assert 'CLIP 检索只输出每图一个向量' in ch7
    assert '### 图像：' in ch8 and '### 音频：' in ch8
    assert '目标设备、功耗或连续流结果' in ch8
    assert (root/'assets/ch07_clip_input_budget.png').is_file()
