"""Pinned downloads are verified with fake local transports, never the network."""

import json
from io import BytesIO
from urllib.error import URLError

import pytest

from projects.audio_event_detection.prepare_data import (
    git_blob_sha, prepare_dataset, store_verified_file, UPSTREAM_REVISION,
)
from tests.projects.test_esc10_adapter import make_dataset


def test_transient_transport_failure_retries_without_disabling_tls(monkeypatch):
    from projects.audio_event_detection import prepare_data as preparation
    calls = []
    waits = []

    def fake_open(request, timeout):
        calls.append((request.full_url, timeout))
        if len(calls) == 1:
            raise URLError("temporary TLS EOF")
        return BytesIO(b"recovered")

    monkeypatch.setattr(preparation, "urlopen", fake_open)
    monkeypatch.setattr(preparation.time, "sleep", waits.append)
    assert preparation.fetch_bytes("https://example.test/file") == b"recovered"
    assert len(calls) == 2
    assert waits == [0.5]


def test_cache_is_verified_and_differing_files_are_preserved(tmp_path):
    payload = b"known upstream content"
    entry = {"size": len(payload), "sha": git_blob_sha(payload)}
    requests = []

    def fetch(url):
        requests.append(url)
        return payload

    store_verified_file(tmp_path, "LICENSE", entry, fetch, UPSTREAM_REVISION)
    store_verified_file(tmp_path, "LICENSE", entry, fetch, UPSTREAM_REVISION)
    assert len(requests) == 1
    assert UPSTREAM_REVISION in requests[0]
    (tmp_path / "LICENSE").write_bytes(b"local modification")
    with pytest.raises(ValueError, match="blob mismatch"):
        store_verified_file(tmp_path, "LICENSE", entry, fetch, UPSTREAM_REVISION)
    assert (tmp_path / "LICENSE").read_bytes() == b"local modification"


def test_bad_upstream_payload_never_becomes_a_cached_file(tmp_path):
    entry = {"size": 3, "sha": git_blob_sha(b"abc")}
    with pytest.raises(ValueError, match="blob mismatch"):
        store_verified_file(tmp_path, "audio/example.wav", entry,
                            lambda _: b"bad", UPSTREAM_REVISION)
    assert not (tmp_path / "audio/example.wav").exists()
    with pytest.raises(ValueError, match="escapes"):
        store_verified_file(tmp_path, "../outside", entry, lambda _: b"abc", UPSTREAM_REVISION)


def test_preparation_downloads_only_selected_files_and_resumes(tmp_path):
    source = tmp_path / "upstream"
    rows = make_dataset(source, per_fold=8, folds=(1, 2, 3, 4, 5))
    paths = ["meta/esc50.csv", "LICENSE", *[f"audio/{row['filename']}" for row in rows]]
    entries = []
    for path in paths:
        payload = (source / path).read_bytes()
        entries.append({"type": "blob", "path": path,
                        "size": len(payload), "sha": git_blob_sha(payload)})
    # An unrelated upstream file must not be requested.
    entries.append({"type": "blob", "path": "audio/unselected.wav", "size": 1, "sha": "bad"})
    calls = []

    def fetch(url):
        calls.append(url)
        if "git/trees" in url:
            return json.dumps({"truncated": False, "tree": entries}).encode()
        relative = url.split(f"/{UPSTREAM_REVISION}/", 1)[1]
        return (source / relative).read_bytes()

    root, output = tmp_path / "cache", tmp_path / "reports"
    report = prepare_dataset(root, output, fetch=fetch, progress=lambda _: None)
    assert report["clip_count"] == 160
    assert report["upstream_git_blobs_verified"]
    assert len(list((root / "audio").glob("*.wav"))) == 160
    assert not (root / "audio/unselected.wav").exists()
    manifest = json.loads((output / "esc10_manifest.json").read_text())
    assert manifest["split_counts"] == {"train": 96, "validation": 32, "test": 32}
    original = (output / "esc10_manifest.json").read_bytes()
    calls.clear()
    prepare_dataset(root, output, fetch=fetch, progress=lambda _: None)
    assert len(calls) == 1  # Refresh tree; cached blobs match without downloading again.
    assert (output / "esc10_manifest.json").read_bytes() == original


def test_incomplete_upstream_tree_is_rejected_before_writing(tmp_path):
    root = tmp_path / "cache"
    with pytest.raises(ValueError, match="truncated"):
        prepare_dataset(root, tmp_path / "reports",
                        fetch=lambda _: b'{"truncated": true, "tree": []}')
    assert not root.exists()
