"""Offline CLAP comparison contracts; fixtures are not pretrained-model results."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from projects.audio_event_detection import real_baseline
from projects.audio_event_detection.real_encoder import (
    MODEL_REVISION, load_inputs, protocol, resample_audio, evaluate_scores,
    run_comparison, unit_features,
)
from projects.audio_event_detection.esc10 import build_manifest
from tests.projects.test_esc10_adapter import make_dataset, REVISION


@pytest.fixture
def local_inputs(tmp_path):
    root = tmp_path / "audio"
    make_dataset(root)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(build_manifest(root, REVISION, require_complete=False)))
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(real_baseline.run_baseline(root, manifest, allow_inspection=True)))
    return root, manifest, baseline


def test_protocol_reuses_exact_texts_and_freezes_selection():
    p = protocol()
    assert len(MODEL_REVISION) == 40
    assert p["texts"] == list(real_baseline.TEXTS)
    assert len(p["texts"]) == 8
    assert "no prompt selection" in p["candidate_training"]
    assert "not independently audited" in p["pretraining_overlap"]


def test_true_resampling_preserves_duration_and_rejects_wrong_input():
    waveform = np.sin(2*np.pi*1000*np.arange(220500)/44100).astype(np.float32)
    result = resample_audio(waveform)
    assert result.shape == (240000,) and result.dtype == np.float32
    assert np.argmax(np.abs(np.fft.rfft(result))) == 5000
    for bad in (waveform[:100], np.full(220500, np.nan), waveform[:, None]):
        with pytest.raises(ValueError):
            resample_audio(bad)


def test_same_class_multi_positive_and_template_sensitivity():
    labels = np.repeat(np.arange(4), 2)
    scores = np.repeat(np.eye(4)[labels], 2, axis=1)
    result = evaluate_scores(scores, labels)
    relevance = np.array(result["relevance"])
    assert relevance.shape == (8, 8)
    assert (relevance.sum(axis=0) == 2).all() and (relevance.sum(axis=1) == 2).all()
    assert result["retrieval"]["text_to_audio"]["map"] == 1
    assert result["template_prediction_changes"] == 0
    scores[:, 1::2] = np.roll(scores[:, 1::2], 1, axis=1)
    changed = evaluate_scores(scores, labels)
    assert changed["template_prediction_changes"] == 8
    assert len(changed["template_classification"]) == 2
    assert "selected_template" not in changed


@pytest.mark.parametrize("bad", [np.zeros((2, 4)), np.full((2, 4), np.nan), np.ones(4), np.ones((3, 4)),
                                 np.full((2, 4), 1e308)])
def test_bad_features_rejected(bad):
    with pytest.raises(ValueError):
        unit_features(bad, 2)


def test_inputs_verify_profile_and_baseline_identities(local_inputs):
    root, manifest, baseline = local_inputs
    with pytest.raises(ValueError, match="inspection"):
        load_inputs(root, manifest, baseline)
    valid = json.loads(baseline.read_text())
    for field, value in (("manifest_sha256", "wrong"), ("classes", ["other"]),
                         ("texts", []), ("split_filenames", {})):
        changed = copy.deepcopy(valid)
        changed[field] = value
        baseline.write_text(json.dumps(changed))
        with pytest.raises(ValueError):
            load_inputs(root, manifest, baseline, allow_inspection=True)


def test_cli_rejects_outputs_inside_raw_data_before_loading_model(local_inputs, monkeypatch):
    import sys
    from projects.audio_event_detection.real_encoder import main
    root, manifest, baseline = local_inputs
    monkeypatch.setattr(sys, "argv", ["real_encoder", "--dataset-root", str(root),
        "--manifest", str(manifest), "--baseline-report", str(baseline),
        "--output-dir", str(root / "new-output")])
    with pytest.raises(ValueError, match="outside the raw dataset"):
        main()
    assert not (root / "new-output").exists()


def test_run_only_encodes_test_audio_and_does_not_refit(local_inputs, monkeypatch):
    root, manifest, baseline = local_inputs
    inputs = load_inputs(root, manifest, baseline, allow_inspection=True)
    before = baseline.read_bytes()
    monkeypatch.setattr(real_baseline, "fit_prototypes", lambda *a: pytest.fail("refitting baseline"))

    class Encoder:
        metadata = dict(kind="offline fixture, not CLAP results")

        def encode(self, waveforms, texts, batch_size):
            assert len(waveforms) == 4  # fixture fold 5 only, not the train/validation files
            assert all(w.shape == (240000,) for w in waveforms)
            assert texts == [t["text"] for t in real_baseline.TEXTS]
            return np.eye(4)[inputs[-1]], np.repeat(np.eye(4), 2, axis=0), {}

    report, arrays = run_comparison(inputs, Encoder())
    assert report["candidate"]["classification"]["accuracy"] == 1
    assert arrays["cosine_scores"].shape == (4, 8)
    assert report["prototype"]["template_prediction_changes"] == 0
    assert baseline.read_bytes() == before
    path = root / inputs[-2][0]["relative_path"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed after validation"):
        run_comparison(inputs, Encoder())


def test_comparison_figure_only_reads_existing_report(tmp_path):
    from projects.audio_event_detection.real_report import write_comparison_figure
    labels = np.arange(4)
    scores = np.repeat(np.eye(4), 2, axis=1)
    result = evaluate_scores(scores, labels)
    report = dict(protocol=protocol(), labels=labels.tolist(), validation_profile="inspection_only",
                  prototype=result, candidate=result)
    source, image = tmp_path / "fixture.json", tmp_path / "fixture.png"
    source.write_text(json.dumps(report))
    before = source.read_bytes()
    write_comparison_figure(source, image)
    assert image.read_bytes().startswith(b"\x89PNG")
    assert source.read_bytes() == before


def test_real_encoder_entrypoints_keep_fixed_class_scope():
    root = Path(__file__).resolve().parents[2]
    page = (root / "projects/audio_event_detection/REAL_ENCODER_COMPARISON.md").read_text()
    for term in (MODEL_REVISION, "预训练数据与 ESC 来源的重叠未独立审计", "0/32", "--comparison", "0.1502"):
        assert term in page
    assert "REAL_ENCODER_COMPARISON.md" in (root / "projects/README.md").read_text()
    chapter = (root / "docs/07_multimodal_llm/02_signal_language_alignment.md").read_text()
    assert "REAL_ENCODER_COMPARISON.md" in chapter
    assert "图 7.2-6" in chapter
