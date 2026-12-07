"""Offline fixtures for ESC metadata, provenance, split and PCM validation."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import pytest

from projects.audio_event_detection.esc10 import (
    CATEGORY_TARGETS, build_manifest, read_pcm16, verify_manifest,
)


REVISION = "a" * 40
COLUMNS = ("filename", "fold", "target", "category", "esc10", "src_file", "take")


def write_metadata(root, rows):
    with (root / "meta/esc50.csv").open("w", newline="", encoding="utf-8") as source:
        writer = csv.DictWriter(source, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def make_dataset(root, per_fold=1, folds=(1, 4, 5)):
    (root / "meta").mkdir(parents=True)
    (root / "audio").mkdir()
    (root / "LICENSE").write_text("Synthetic fixture attribution; not ESC recordings.")
    rows = []
    for category, target in CATEGORY_TARGETS.items():
        for fold in folds:
            for _ in range(per_fold):
                index = len(rows)
                source_id = str(10000 + index)
                filename = f"{fold}-{source_id}-A-{target}.wav"
                rows.append(dict(filename=filename, fold=fold, target=target,
                                 category=category, esc10="True", src_file=source_id, take="A"))
                samples = ((np.arange(220500, dtype=np.int32) + index) % 65536 - 32768)
                with wave.open(str(root / "audio" / filename), "wb") as audio_file:
                    audio_file.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
                    audio_file.writeframes(samples.astype("<i2").tobytes())
    write_metadata(root, rows)
    return rows


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "esc"
    rows = make_dataset(root)
    return root, rows


def test_complete_manifest_has_expected_counts_and_normalized_pcm(tmp_path):
    make_dataset(tmp_path, per_fold=8, folds=(1, 2, 3, 4, 5))
    result = build_manifest(tmp_path, REVISION)
    assert result["clip_count"] == 160
    assert result["split_counts"] == {"train": 96, "validation": 32, "test": 32}
    assert result["complete_class_fold_counts"]
    assert result["validation_profile"] == "complete"
    waveform, info = read_pcm16(tmp_path / result["records"][0]["relative_path"])
    assert waveform.dtype == np.float32
    assert waveform.shape == (220500,)
    assert -1 <= waveform.min() <= waveform.max() < 1
    assert info["sample_rate_hz"] == 44100


def test_partial_data_requires_explicit_inspection_profile(dataset):
    root, _ = dataset
    with pytest.raises(ValueError, match="160 total"):
        build_manifest(root, REVISION)
    result = build_manifest(root, REVISION, require_complete=False)
    assert result["clip_count"] == 12
    assert result["validation_profile"] == "inspection_only"
    assert not result["complete_class_fold_counts"]
    assert result == build_manifest(root, REVISION, require_complete=False)
    verify_manifest(result, json.loads(json.dumps(result)))


def test_revision_and_required_provenance_are_checked(dataset):
    root, _ = dataset
    with pytest.raises(ValueError, match="40-character"):
        build_manifest(root, "main", require_complete=False)
    (root / "LICENSE").unlink()
    with pytest.raises(ValueError, match="LICENSE"):
        build_manifest(root, REVISION, require_complete=False)


def test_missing_metadata_columns_are_rejected(dataset):
    root, _ = dataset
    (root / "meta/esc50.csv").write_text("filename,fold\na.wav,1\n")
    with pytest.raises(ValueError, match="required ESC columns"):
        build_manifest(root, REVISION, require_complete=False)


@pytest.mark.parametrize("field,value,match", [
    ("fold", "6", "out of range"),
    ("fold", "abc", "invalid fold"),
    ("esc10", "maybe", "invalid esc10"),
    ("esc10", "False", "incorrect selected"),
    ("category", "cat", "incorrect category"),
    ("filename", "../escape.wav", "filename/fields"),
])
def test_invalid_metadata_fails_before_audio_import(dataset, field, value, match):
    root, rows = dataset
    rows[0][field] = value
    write_metadata(root, rows)
    with pytest.raises(ValueError, match=match):
        build_manifest(root, REVISION, require_complete=False)


def test_duplicate_filenames_and_source_leakage_are_rejected(dataset):
    root, rows = dataset
    write_metadata(root, rows + [rows[0]])
    with pytest.raises(ValueError, match="duplicate filename"):
        build_manifest(root, REVISION, require_complete=False)
    rows[1]["src_file"] = rows[0]["src_file"]
    rows[1]["filename"] = f"4-{rows[0]['src_file']}-A-0.wav"
    write_metadata(root, rows)
    with pytest.raises(ValueError, match="crosses folds"):
        build_manifest(root, REVISION, require_complete=False)


def test_excluded_cross_class_source_is_audited_without_entering_experiment(dataset):
    root, rows = dataset
    source_id = rows[0]["src_file"]
    excluded = dict(filename=f"4-{source_id}-A-37.wav", fold=4, target=37,
                    category="clock_alarm", esc10="False", src_file=source_id, take="A")
    write_metadata(root, rows + [excluded])
    result = build_manifest(root, REVISION, require_complete=False)
    assert result["clip_count"] == 12
    assert len(result["full_metadata_source_audit"]) == 1
    audit = result["full_metadata_source_audit"][0]
    assert audit["src_file"] == source_id
    assert {row["selected"] for row in audit["entries"]} == {True, False}


def test_missing_or_truncated_wav_is_not_silently_skipped(dataset):
    root, rows = dataset
    path = root / "audio" / rows[0]["filename"]
    original = path.read_bytes()
    path.unlink()
    with pytest.raises(ValueError, match="missing"):
        build_manifest(root, REVISION, require_complete=False)
    path.write_bytes(original[:-10])
    with pytest.raises(ValueError, match="truncated"):
        build_manifest(root, REVISION, require_complete=False)


def test_wrong_sample_rate_is_not_relabelled_or_resampled(dataset):
    root, rows = dataset
    path = root / "audio" / rows[0]["filename"]
    with wave.open(str(path), "wb") as source:
        source.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        source.writeframes(b"\x00\x00" * 40000)
    with pytest.raises(ValueError, match="44100 Hz"):
        build_manifest(root, REVISION, require_complete=False)


def test_duplicate_audio_across_folds_is_rejected(dataset):
    root, rows = dataset
    first, second = [root / "audio" / row["filename"] for row in rows[:2]]
    second.write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="identical audio bytes cross folds"):
        build_manifest(root, REVISION, require_complete=False)


def test_frozen_manifest_detects_audio_and_license_drift(dataset):
    root, rows = dataset
    frozen = build_manifest(root, REVISION, require_complete=False)
    path = root / "audio" / rows[0]["filename"]
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="records"):
        verify_manifest(build_manifest(root, REVISION, require_complete=False), frozen)
    (root / "LICENSE").write_text("Changed fixture license")
    with pytest.raises(ValueError, match="license_sha256"):
        verify_manifest(build_manifest(root, REVISION, require_complete=False), frozen)


def test_cli_writes_relocatable_manifest_and_verifies_it(dataset, tmp_path):
    root, _ = dataset
    output = tmp_path / "manifest.json"
    command = [sys.executable, "-m", "projects.audio_event_detection.esc10",
               "--dataset-root", str(root), "--upstream-revision", REVISION,
               "--allow-incomplete", "--output", str(output)]
    cwd = Path(__file__).resolve().parents[2]
    subprocess.run(command, cwd=cwd, check=True, capture_output=True)
    assert str(root) not in output.read_text()
    verified = tmp_path / "verified.json"
    subprocess.run(command[:-1] + [str(verified), "--expected-manifest", str(output)],
                   cwd=cwd, check=True, capture_output=True)
    assert output.read_bytes() == verified.read_bytes()
    blocked = subprocess.run(command[:-1] + [str(root / "manifest.json")],
                             cwd=cwd, capture_output=True, text=True)
    assert blocked.returncode == 2
    assert "outside the raw dataset" in blocked.stderr
