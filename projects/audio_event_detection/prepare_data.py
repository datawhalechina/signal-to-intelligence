"""Explicitly download and verify the pinned four-class ESC-10 subset."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .esc10 import CATEGORY_TARGETS, FOLD_SPLITS, _read_metadata, build_manifest
from .main import DEFAULT_OUTPUT_DIR


UPSTREAM_REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[2] / "data/external/esc10-four-class"
UPSTREAM = "https://raw.githubusercontent.com/karolpiczak/ESC-50"
TREE_API = "https://api.github.com/repos/karolpiczak/ESC-50/git/trees"


def fetch_bytes(url: str, limit: int = 4 * 1024 * 1024) -> bytes:
    """Use inherited proxy and TLS configuration; bound individual responses."""
    request = Request(url, headers={"User-Agent": "signal-to-intelligence-data-preparation"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=30) as response:
                payload = response.read(limit + 1)
            break
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            retry_after = error.headers.get("Retry-After", "") if error.headers else ""
            if retry_after.isdigit() and int(retry_after) > 30:
                raise
            time.sleep(max(float(retry_after) if retry_after.isdigit() else 0,
                           0.5 * 2**attempt))
        except (URLError, TimeoutError, IncompleteRead):
            if attempt == 3:
                raise
            time.sleep(0.5 * 2**attempt)
    if len(payload) > limit:
        raise ValueError("upstream response exceeds configured size limit")
    return payload


def git_blob_sha(payload: bytes) -> str:
    return hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()


def store_verified_file(root: Path, relative_path: str, entry: dict, fetch, revision: str):
    """Reuse matching cache; create new files exclusively, never overwrite differences."""
    path = root / relative_path
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"path escapes dataset root: {relative_path}")
    if path.exists():
        payload = path.read_bytes()
    else:
        payload = fetch(f"{UPSTREAM}/{revision}/{relative_path}")
    if len(payload) != entry["size"] or git_blob_sha(payload) != entry["sha"]:
        raise ValueError(f"upstream blob mismatch; existing files preserved: {relative_path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            try:
                output.write(payload)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
    return relative_path


def _write_new_or_equal(path: Path, result: dict):
    payload = json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise ValueError(f"refusing to overwrite a different report: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(payload)


def prepare_dataset(
    dataset_root: Path, output_dir: Path, revision: str = UPSTREAM_REVISION,
    workers: int = 4, fetch=fetch_bytes, progress=print,
) -> dict:
    """Fetch metadata/license and exactly 160 clips; emit manifest and provenance."""
    dataset_root, output_dir = Path(dataset_root).resolve(), Path(output_dir).resolve()
    if not re.fullmatch(r"[a-f0-9]{40}", revision) or not 1 <= workers <= 8:
        raise ValueError("requires a full lowercase commit ID and 1-8 workers")
    if output_dir.is_relative_to(dataset_root):
        raise ValueError("reports must be outside the raw dataset directory")
    tree = json.loads(fetch(f"{TREE_API}/{revision}?recursive=1"))
    if tree.get("truncated") is not False:
        raise ValueError("upstream Git tree is truncated or invalid")
    entries = {item["path"]: item for item in tree["tree"] if item["type"] == "blob"}
    dataset_root.mkdir(parents=True, exist_ok=True)
    for relative in ("meta/esc50.csv", "LICENSE"):
        store_verified_file(dataset_root, relative, entries[relative], fetch, revision)
    rows = _read_metadata(dataset_root / "meta/esc50.csv")
    counts = Counter((row["category"], row["fold"]) for row in rows)
    if dict(counts) != {(category, fold): 8
                        for category in CATEGORY_TARGETS for fold in FOLD_SPLITS}:
        raise ValueError("upstream selection must contain exactly 160 balanced clips")
    paths = [f"audio/{row['filename']}" for row in rows]
    for path in paths:
        if path not in entries:
            raise ValueError(f"audio missing from upstream tree: {path}")
    progress(f"Pinned ESC-50 revision: {revision}; preparing {len(paths)} clips")

    def get_one(path):
        return store_verified_file(dataset_root, path, entries[path], fetch, revision)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, _ in enumerate(executor.map(get_one, paths), 1):
            if index % 20 == 0:
                progress(f"Verified {index}/{len(paths)} clips")
    manifest = build_manifest(dataset_root, revision)
    selected_paths = ["meta/esc50.csv", "LICENSE", *paths]
    provenance = {
        "schema_version": 1, "upstream_revision": revision,
        "upstream_git_blobs_verified": True,
        "tree_url": f"{TREE_API}/{revision}?recursive=1",
        "git_blobs": {path: {"sha": entries[path]["sha"], "size": entries[path]["size"]}
                      for path in selected_paths},
        "clip_count": len(paths),
        "license": "ESC-10 attribution terms; retain upstream LICENSE with per-clip credits",
    }
    _write_new_or_equal(output_dir / "esc10_manifest.json", manifest)
    _write_new_or_equal(output_dir / "esc10_preparation.json", provenance)
    progress(f"Validated complete split counts: {manifest['split_counts']}")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--revision", default=UPSTREAM_REVISION)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        prepare_dataset(args.dataset_root, args.output_dir, args.revision, args.workers)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"ESC-10 preparation failed: {error}\n")


if __name__ == "__main__":
    main()
