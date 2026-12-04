"""Tests for the audio-event representation and language-alignment project."""

import numpy as np
import wave
from dataclasses import replace

from projects.audio_event_detection.data import build_dataset
from projects.audio_event_detection.encoders import (
    encode_audio, infer_audio_attributes, stft_magnitude,
)
from projects.audio_event_detection.main import (
    run_experiment, serializable_summary, write_audio_samples,
)


def test_dataset_has_controlled_multi_positive_relevance():
    audio_records, captions, relevance = build_dataset(seed=42)

    assert len(audio_records) == 12
    assert len(captions) == 24
    assert relevance.shape == (12, 24)
    assert np.all(np.count_nonzero(relevance, axis=1) == 2)
    assert np.all(np.count_nonzero(relevance, axis=0) == 1)
    assert {caption.style for caption in captions} == {"exact", "paraphrase"}


def test_waveform_features_recover_controlled_event_attributes():
    audio_records, _, _ = build_dataset(seed=42)

    inferred = [infer_audio_attributes(record) for record in audio_records]
    expected = [(record.event, record.rate, record.timing) for record in audio_records]

    assert inferred == expected


def test_complete_event_representation_beats_incomplete_views():
    result = run_experiment(seed=42)
    baselines = result["baselines"]
    full = baselines["event_tokens"]
    timing = baselines["waveform_timing_only"]
    spectrum = baselines["global_spectrum_without_timing"]

    assert result["signal_checks"]["attribute_extraction_accuracy"] == 1.0
    assert full["metrics"]["audio_to_text"]["recall_at_1"] == 1.0
    assert full["metrics"]["text_to_audio"]["recall_at_1"] == 1.0
    assert timing["metrics"]["audio_to_text"]["recall_at_1"] < 0.5
    assert spectrum["metrics"]["audio_to_text"]["recall_at_1"] == 0.5
    assert full["hard_negative_margin"] > spectrum["hard_negative_margin"]


def test_global_spectrum_ablation_exposes_temporal_ambiguity():
    result = run_experiment(seed=42)
    errors = result["baselines"]["global_spectrum_without_timing"][
        "audio_to_text_error_examples"
    ]

    assert errors
    assert all(item["wrong_attributes"] == ["timing"] for item in errors)


def test_pairing_errors_reduce_text_to_audio_retrieval():
    result = run_experiment(seed=42, mismatch_count=4)
    full = result["baselines"]["event_tokens"]["metrics"]["text_to_audio"]
    corrupted = result["baselines"]["event_tokens_with_pairing_errors"]
    summary = serializable_summary(result)

    assert len(summary["mismatched_caption_ids"]) == 4
    assert corrupted["metrics"]["text_to_audio"]["recall_at_1"] < full["recall_at_1"]
    assert corrupted["audio_to_text_error_count"] > 0
    assert summary["data_kind"] == "synthetic_audio_events"


def test_experiment_is_deterministic_for_fixed_seed():
    first = serializable_summary(run_experiment(seed=7))
    second = serializable_summary(run_experiment(seed=7))

    assert first == second


def test_exact_shift_preserves_global_magnitude_but_moves_stft_energy():
    records, _, _ = build_dataset()
    for early, late in zip(records[::2], records[1::2]):
        assert np.array_equal(late.waveform, np.roll(early.waveform, 8000))
        np.testing.assert_allclose(
            np.abs(np.fft.rfft(early.waveform)),
            np.abs(np.fft.rfft(late.waveform)), atol=1e-10,
        )
        early_stft = stft_magnitude(early.waveform)
        late_stft = stft_magnitude(late.waveform)
        midpoint = early_stft.shape[1] // 2
        assert np.sum(early_stft[:, :midpoint] ** 2) > np.sum(early_stft[:, midpoint:] ** 2)
        assert np.sum(late_stft[:, :midpoint] ** 2) < np.sum(late_stft[:, midpoint:] ** 2)


def test_spectrum_encoder_uses_observation_without_label_metadata():
    records, _, _ = build_dataset()
    record = records[0]
    altered = replace(record, event="pulse", rate="high", timing="late", audio_id="other")
    assert infer_audio_attributes(record, "spectrum") == infer_audio_attributes(altered, "spectrum")
    embeddings = encode_audio(records, include_timing=False, representation="spectrum")
    np.testing.assert_array_equal(embeddings[::2], embeddings[1::2])
    with np.testing.assert_raises(ValueError):
        encode_audio(records, representation="spectrum")


def test_written_audio_has_correct_pcm_format_and_duration(tmp_path):
    records, _, _ = build_dataset()
    paths = write_audio_samples(records[:1], tmp_path)
    with wave.open(str(paths[0]), "rb") as audio_file:
        assert audio_file.getframerate() == 8000
        assert audio_file.getnchannels() == 1
        assert audio_file.getsampwidth() == 2
        assert audio_file.getnframes() == 16000


def test_noise_has_requested_realized_whole_clip_snr():
    from projects.audio_event_detection.robustness import add_noise_at_snr
    from projects.audio_event_detection.data import synthesize_event

    clean = synthesize_event("tone", "low", "early", noise_std=0)
    for requested in (-10, 0, 20):
        noisy = add_noise_at_snr(clean, requested, np.random.default_rng(7))
        actual = 10 * np.log10(np.mean(clean**2) / np.mean((noisy - clean)**2))
        np.testing.assert_allclose(actual, requested, atol=1e-10)


def test_frequency_shift_preserves_timing_and_does_not_change_pulses():
    from projects.audio_event_detection.data import synthesize_event

    for event in ("tone", "pulse"):
        clean = synthesize_event(event, "low", "early", noise_std=0)
        shifted = synthesize_event(event, "low", "early", noise_std=0, frequency_scale=1.1)
        assert np.sum(shifted[:8000] ** 2) > np.sum(shifted[8000:] ** 2)
        if event == "pulse":
            np.testing.assert_array_equal(clean, shifted)
        else:
            peak = np.argmax(np.abs(np.fft.rfft(shifted))) / 2
            assert peak == 484


def test_robustness_keeps_candidates_fixed_and_exposes_mismatch_failures():
    from projects.audio_event_detection.robustness import run_robustness

    result = run_robustness(seeds=(42,), snrs=(0,), scales=(1.0, 1.1))
    nominal = result["rows"][1]
    shifted = result["rows"][2]
    assert nominal["attribute_accuracy"] == 1.0
    assert shifted["attribute_accuracy"] < nominal["attribute_accuracy"]
    assert shifted["errors"]
    for row in result["rows"]:
        assert row["metrics"]["audio_to_text"]["candidate_count"] == 24
        assert row["metrics"]["text_to_audio"]["candidate_count"] == 12


def test_temporal_pooling_preserves_full_frames_and_averages_single_bin():
    from projects.audio_event_detection.compression import pool_time

    magnitude = np.arange(24, dtype=float).reshape(3, 8)
    np.testing.assert_array_equal(pool_time(magnitude, 8), magnitude)
    np.testing.assert_allclose(pool_time(magnitude, 1), magnitude.mean(axis=1, keepdims=True))
    for invalid in (0, 9):
        with np.testing.assert_raises(ValueError):
            pool_time(magnitude, invalid)


def test_compression_measures_array_storage_and_keeps_retrieval_candidates_fixed():
    from projects.audio_event_detection.compression import run_compression

    result = run_compression(bins=(124, 1), repeats=1)
    full, pooled = result["rows"]
    assert full["attribute_accuracy"] == 1.0
    assert pooled["attribute_accuracy"] < full["attribute_accuracy"]
    for row in result["rows"]:
        assert row["feature_bytes_per_clip"] == 129 * row["time_bins"] * 8
        assert row["template_bank_bytes"] == 12 * row["feature_bytes_per_clip"]
        assert row["metrics"]["audio_to_text"]["candidate_count"] == 24
        assert row["metrics"]["text_to_audio"]["candidate_count"] == 12
