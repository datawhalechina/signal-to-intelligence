"""Validate a local four-class ESC-10 subset and produce a reproducible manifest."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import wave

import numpy as np

from .main import DEFAULT_OUTPUT_DIR


CATEGORY_TARGETS = {"dog": 0, "rain": 10, "clock_tick": 38, "chainsaw": 41}
FOLD_SPLITS = {1: "train", 2: "train", 3: "train", 4: "validation", 5: "test"}
REQUIRED_COLUMNS = {"filename", "fold", "target", "category", "esc10", "src_file", "take"}


def sha256_file(path: Path) -> str:
    """Hash file contents without loading the whole file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_pcm16(path: Path) -> tuple[np.ndarray, dict]:
    """Read a complete official-format mono, 44.1 kHz, five-second PCM16 clip."""
    try:
        with wave.open(str(path), "rb") as source:
            params = source.getparams()
            if (params.nchannels, params.sampwidth, params.framerate,
                    params.nframes, params.comptype) != (1, 2, 44100, 220500, "NONE"):
                raise ValueError(f"{path.name}: expected mono PCM16, 44100 Hz, 5 seconds")
            raw = source.readframes(params.nframes)
            if len(raw) != params.nframes * 2:
                raise ValueError(f"{path.name}: truncated WAV payload")
    except (wave.Error, EOFError) as error:
        raise ValueError(f"{path.name}: invalid PCM WAV: {error}") from error
    waveform = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return waveform, {"sample_rate_hz": 44100, "channels": 1, "sample_width_bytes": 2,
                      "frame_count": 220500, "duration_seconds": 5.0}


def _read_metadata(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError("metadata is missing required ESC columns")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("metadata contains duplicate column names")
        rows = []
        filenames = set()
        source_folds = {}
        for line_number, raw in enumerate(reader, 2):
            if any(raw.get(name) is None for name in REQUIRED_COLUMNS):
                raise ValueError(f"metadata line {line_number}: missing values")
            item = {name: raw[name].strip() for name in REQUIRED_COLUMNS}
            try:
                item["fold"] = int(item["fold"])
                item["target"] = int(item["target"])
            except ValueError as error:
                raise ValueError(f"metadata line {line_number}: invalid fold or target") from error
            if item["fold"] not in FOLD_SPLITS or not 0 <= item["target"] < 50:
                raise ValueError(f"metadata line {line_number}: fold or target out of range")
            if item["esc10"].lower() not in ("true", "false"):
                raise ValueError(f"metadata line {line_number}: invalid esc10 flag")
            item["esc10"] = item["esc10"].lower() == "true"
            expected_name = f"{item['fold']}-{item['src_file']}-{item['take']}-{item['target']}.wav"
            if (not re.fullmatch(r"\d+", item["src_file"])
                    or not re.fullmatch(r"[A-Z]+", item["take"])
                    or item["filename"] != expected_name):
                raise ValueError(f"metadata line {line_number}: filename/fields disagree")
            if item["filename"] in filenames:
                raise ValueError(f"duplicate filename: {item['filename']}")
            filenames.add(item["filename"])
            if item["category"] in CATEGORY_TARGETS:
                if (not item["esc10"]
                        or item["target"] != CATEGORY_TARGETS[item["category"]]):
                    raise ValueError(
                        f"incorrect selected category/target/esc10: {item['filename']}"
                    )
                previous = source_folds.setdefault(item["src_file"], item["fold"])
                if previous != item["fold"]:
                    raise ValueError(f"source recording crosses folds: {item['src_file']}")
                rows.append(item)
            elif item["target"] in CATEGORY_TARGETS.values():
                raise ValueError(f"selected target has incorrect category: {item['filename']}")
    return sorted(rows, key=lambda row: row["filename"])


def metadata_source_audit(path: Path) -> list[dict]:
    """Retain full-table source/fold anomalies, including excluded categories."""
    sources = {}
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            sources.setdefault(row["src_file"], []).append({
                "filename": row["filename"], "fold": int(row["fold"]),
                "category": row["category"], "selected": row["category"] in CATEGORY_TARGETS,
            })
    return [{"src_file": key, "entries": sorted(rows, key=lambda row: row["filename"])}
            for key, rows in sorted(sources.items()) if len({row["fold"] for row in rows}) > 1]


def build_manifest(
    dataset_root: Path, upstream_revision: str, require_complete: bool = True,
) -> dict:
    """Inspect local files only; revision is a user declaration, not an authenticity check."""
    dataset_root = Path(dataset_root).resolve()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", upstream_revision):
        raise ValueError("upstream_revision must be a full 40-character commit ID")
    metadata_path = dataset_root / "meta/esc50.csv"
    license_path = dataset_root / "LICENSE"
    if not metadata_path.is_file() or not license_path.is_file():
        raise ValueError("dataset root must contain meta/esc50.csv and LICENSE")
    rows = _read_metadata(metadata_path)
    counts = Counter((row["category"], row["fold"]) for row in rows)
    expected_counts = {(category, fold): 8 for category in CATEGORY_TARGETS for fold in FOLD_SPLITS}
    complete = dict(counts) == expected_counts
    if not rows or (require_complete and not complete):
        raise ValueError("expected four categories with 8 clips per category per fold (160 total)")
    if {row["category"] for row in rows} != set(CATEGORY_TARGETS):
        raise ValueError("selected subset must include all four categories")

    records = []
    hash_folds = {}
    audio_root = (dataset_root / "audio").resolve()
    for row in rows:
        path = (audio_root / row["filename"]).resolve()
        if not path.is_relative_to(audio_root) or not path.is_file():
            raise ValueError(f"missing or out-of-root audio file: {row['filename']}")
        _, audio_info = read_pcm16(path)
        digest = sha256_file(path)
        if hash_folds.setdefault(digest, row["fold"]) != row["fold"]:
            raise ValueError(f"identical audio bytes cross folds: {row['filename']}")
        records.append({
            **row, "split": FOLD_SPLITS[row["fold"]],
            "relative_path": f"audio/{row['filename']}",
            "sha256": digest, **audio_info,
        })
    return {
        "schema_version": 1,
        "data_kind": "local_esc10_four_class_manifest",
        "declared_upstream_revision": upstream_revision.lower(),
        "revision_verification": "user-declared; not independently verified",
        "metadata_sha256": sha256_file(metadata_path),
        "license_sha256": sha256_file(license_path),
        "license_source": "local LICENSE; retain upstream per-clip attributions",
        "validation_profile": "complete" if require_complete else "inspection_only",
        "complete_class_fold_counts": complete,
        "category_targets": CATEGORY_TARGETS,
        "fold_splits": {str(key): value for key, value in FOLD_SPLITS.items()},
        "clip_count": len(records),
        "split_counts": dict(sorted(Counter(row["split"] for row in records).items())),
        "class_fold_counts": {
            category: {str(fold): counts[category, fold] for fold in FOLD_SPLITS}
            for category in CATEGORY_TARGETS
        },
        "source_group_scope": "hard fold separation for selected four-class subset",
        "full_metadata_source_audit": metadata_source_audit(metadata_path),
        "records": records,
    }


def verify_manifest(actual: dict, expected: dict) -> None:
    """Reject content, split, format, revision or validation-profile drift."""
    if actual != expected:
        fields = sorted(key for key in set(actual) | set(expected)
                        if actual.get(key) != expected.get(key))
        raise ValueError(f"manifest drift in fields: {', '.join(fields)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--upstream-revision", required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "esc10_manifest.json")
    parser.add_argument("--expected-manifest", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Inspection only: relax counts; never a complete benchmark")
    args = parser.parse_args()
    try:
        if args.output.resolve().is_relative_to(args.dataset_root.resolve()):
            raise ValueError("output must be outside the raw dataset directory")
        if args.expected_manifest and args.output.resolve() == args.expected_manifest.resolve():
            raise ValueError("output must not overwrite the frozen expected manifest")
        result = build_manifest(args.dataset_root, args.upstream_revision,
                                require_complete=not args.allow_incomplete)
        if args.expected_manifest:
            verify_manifest(result, json.loads(args.expected_manifest.read_text(encoding="utf-8")))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"ESC-10 validation failed: {error}\n")
    print(f"Validated {result['clip_count']} clips ({result['validation_profile']})")
    print(f"Saved manifest to {args.output}")


if __name__ == "__main__":
    main()
