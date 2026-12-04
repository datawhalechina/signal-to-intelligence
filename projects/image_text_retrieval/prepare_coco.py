"""Prepare local official caption annotations and explicitly optional image downloads."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from .coco import build_manifest, image_path, load_manifest, select_images, sha256_file


def prepare_dataset(
    annotation_path,
    image_root,
    manifest_path,
    limit=50,
    expected_sha256=None,
    download_images=False,
    fetch=None,
    exclude_manifest=None,
):
    excluded_ids, excluded_hashes = set(), set()
    if exclude_manifest is not None:
        protected, _, _, _ = load_manifest(exclude_manifest, image_root)
        excluded_ids = {item["id"] for item in protected["images"]}
        excluded_hashes = {item["sha256"] for item in protected["images"]}
    records, _ = select_images(annotation_path, limit, expected_sha256, excluded_ids)
    image_root, manifest_path = Path(image_root), Path(manifest_path)
    for record in records:
        path = image_path(image_root, record["file_name"])
        if path.exists():
            continue
        if not download_images:
            raise FileNotFoundError(f"missing {path}; image download requires --download-images")
        if fetch is None:
            request = Request(
                record["source_url"], headers={"User-Agent": "signal-to-intelligence"}
            )
            with urlopen(request, timeout=30) as response:
                payload = response.read(10 * 1024 * 1024 + 1)
        else:
            payload = fetch(record["source_url"])
        if not payload or len(payload) > 10 * 1024 * 1024:
            raise ValueError("empty or oversized image response")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)
    manifest = build_manifest(annotation_path, image_root, limit, expected_sha256,
                              excluded_ids, excluded_hashes)
    if exclude_manifest is not None:
        manifest["purpose"] = "separate pool for grouped alignment training; not the protected gallery"
        manifest["selection"]["excluded_image_ids"] = sorted(excluded_ids)
        manifest["protected_manifest_sha256"] = sha256_file(exclude_manifest)
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("refusing to replace a different frozen manifest")
    else:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--annotation-sha256")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--download-images", action="store_true")
    parser.add_argument("--exclude-manifest", type=Path,
                        help="exclude a verified existing gallery by image ID and content hash")
    args = parser.parse_args()
    manifest = prepare_dataset(
        args.annotations,
        args.images_dir,
        args.manifest,
        args.limit,
        args.annotation_sha256,
        args.download_images,
        exclude_manifest=args.exclude_manifest,
    )
    print(f"Frozen {len(manifest['images'])} images; split assignment is a separate step.")
    print(f"Annotation SHA-256: {manifest['annotation_sha256']}")
    print(f"Manifest: {args.manifest}")


if __name__ == "__main__":
    main()
