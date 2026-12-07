"""Feature, leakage and multi-positive checks without downloading recordings."""

import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import pytest

from projects.audio_event_detection import real_baseline as baseline
from projects.audio_event_detection.esc10 import build_manifest
from projects.retrieval_metrics import evaluate_retrieval
from tests.projects.test_esc10_adapter import make_dataset, REVISION


def test_map_accounts_for_all_positives_and_stable_ties():
    scores = np.array([[4, 3, 2, 1], [1, 1, 1, 1]])
    relevance = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=bool)
    result = evaluate_retrieval(scores, relevance, recall_ks=(1, 3))
    # AP: (1 + 2/3)/2 and (1/2 + 2/4)/2, respectively.
    assert result.metrics["map"] == pytest.approx((5 / 6 + 1 / 2) / 2)
    assert result.metrics["recall_at_1"] == 0.5
    assert result.metrics["mrr"] == 0.75


def test_class_text_relevance_has_multiple_audio_positives():
    labels = np.repeat(np.arange(4), 2)
    scores = np.full((8, 4), -1.0)
    scores[np.arange(8), labels] = 1.0
    result = baseline.evaluate_class_retrieval(scores, labels)
    relevance = np.array(result["relevance"])
    assert relevance.shape == (8, 8)
    np.testing.assert_array_equal(relevance.sum(axis=0), 2)
    np.testing.assert_array_equal(relevance.sum(axis=1), 2)
    assert result["retrieval"]["text_to_audio"]["map"] == 1.0
    assert result["classification"]["macro_f1"] == 1.0


def test_features_preserve_duration_and_are_finite_for_silence():
    time = np.arange(220500) / 44100
    low = np.sin(2 * np.pi * 500 * time)
    high = np.sin(2 * np.pi * 3000 * time)
    low_features = baseline.extract_features(low)
    assert low_features.shape == (32,)
    assert baseline.extract_features(low, 8).shape == (256,)
    assert np.isfinite(baseline.extract_features(np.zeros(220500))).all()
    assert np.argmax(low_features) < np.argmax(baseline.extract_features(high))
    with pytest.raises(ValueError, match="five-second"):
        baseline.extract_features(low[:8000])


def test_scaler_and_centroids_are_train_only_and_read_only():
    train = np.array([[0, 5], [2, 5], [4, 5], [6, 5]], dtype=float)
    model = baseline.fit_prototypes(train, np.arange(4))
    np.testing.assert_array_equal(model.mean, train.mean(axis=0))
    assert model.scale[1] == 1.0
    frozen = model.to_dict()
    model.score(np.full((10, 2), 10000.0))
    assert model.to_dict() == frozen
    with pytest.raises(ValueError):
        model.mean[0] = 0
    with pytest.raises(ValueError, match="all four"):
        baseline.fit_prototypes(train[:3], np.arange(3))


@pytest.fixture
def local_data(tmp_path):
    root = tmp_path / "esc"
    rows = make_dataset(root)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(build_manifest(root, REVISION, require_complete=False)))
    return root, manifest, rows


def test_pipeline_selects_before_extracting_test_features(local_data, monkeypatch):
    root, manifest, rows = local_data
    with pytest.raises(ValueError, match="allow-inspection"):
        baseline.run_baseline(root, manifest)
    extracted = []
    original = baseline.extract_features

    def traced(waveform, bins):
        extracted.append(int(round((float(waveform[0]) + 1) * 32768)))
        return original(waveform, bins)

    monkeypatch.setattr(baseline, "extract_features", traced)
    result = baseline.run_baseline(root, manifest, allow_inspection=True)
    test_ids = {index for index, row in enumerate(rows) if row["fold"] == 5}
    assert len(extracted) == 20
    assert not test_ids.intersection(extracted[:-4])
    assert set(extracted[-4:]) == test_ids
    assert result["validation_profile"] == "inspection_only"
    assert len(result["test"]["selected"]["class_scores"]) == 4
    assert len(result["texts"]) == 8
    assert "map" in result["test"]["selected"]["retrieval"]["text_to_audio"]


def test_test_waveforms_do_not_change_selection_or_fitted_model(local_data):
    root, manifest, rows = local_data
    first = baseline.run_baseline(root, manifest, allow_inspection=True)
    for index, row in enumerate(rows):
        if row["fold"] != 5:
            continue
        time = np.arange(220500) / 44100
        samples = (10000 * np.sin(2 * np.pi * (400 + 30 * index) * time)).astype("<i2")
        with wave.open(str(root / "audio" / row["filename"]), "wb") as audio_file:
            audio_file.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
            audio_file.writeframes(samples.tobytes())
    # Old manifest rejects drift; explicitly rebuild only for this leakage test.
    with pytest.raises(ValueError, match="manifest drift"):
        baseline.run_baseline(root, manifest, allow_inspection=True)
    manifest.write_text(json.dumps(build_manifest(root, REVISION, require_complete=False)))
    second = baseline.run_baseline(root, manifest, allow_inspection=True)
    assert first["selection"] == second["selection"]
    assert first["frozen_model"] == second["frozen_model"]
    assert first["test"]["selected"]["class_scores"] != second["test"]["selected"]["class_scores"]


def test_cli_keeps_inspection_explicit_and_preserves_manifest(local_data, tmp_path):
    root, manifest, _ = local_data
    frozen = manifest.read_bytes()
    output = tmp_path / "baseline.json"
    command = [sys.executable, "-m", "projects.audio_event_detection.real_baseline",
               "--dataset-root", str(root), "--manifest", str(manifest),
               "--output", str(output)]
    cwd = Path(__file__).resolve().parents[2]
    failed = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    assert failed.returncode == 2
    assert not output.exists()
    subprocess.run(command + ["--allow-inspection"], cwd=cwd, capture_output=True, check=True)
    report = json.loads(output.read_text())
    assert report["validation_profile"] == "inspection_only"
    assert report["frozen_model"]["time_bins"] in (1, 8)
    assert manifest.read_bytes() == frozen
