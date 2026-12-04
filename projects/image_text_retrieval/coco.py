"""Freeze a small, license-filtered COCO val2017 caption retrieval gallery."""

import hashlib
import json
from pathlib import Path

import numpy as np


# Official COCO bucket via S3 HTTPS; the dotted bucket hostname has a TLS mismatch.
COCO_STORAGE_URL = "https://s3.amazonaws.com/images.cocodataset.org"
ANNOTATIONS_URL = f"{COCO_STORAGE_URL}/annotations/annotations_trainval2017.zip"
TERMS_URL = "https://cocodataset.org/#termsofuse"
ALLOWED_LICENSES = {4: "by", 5: "by-sa"}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_license(license_record):
    identifier = license_record["id"]
    expected = ALLOWED_LICENSES.get(identifier)
    url = license_record.get("url", "").replace("http://", "https://").rstrip("/")
    if expected is None or url != f"https://creativecommons.org/licenses/{expected}/2.0":
        raise ValueError("only COCO's recorded CC BY 2.0 / CC BY-SA 2.0 images are selected")


def select_images(annotation_path, limit=50, expected_sha256=None, excluded_ids=()):
    """Select lowest IDs with eligible licenses; keep all human captions per image."""
    if limit < 2:
        raise ValueError("retrieval requires at least two images")
    actual_hash = sha256_file(annotation_path)
    if expected_sha256 is not None and actual_hash != expected_sha256:
        raise ValueError("annotation SHA-256 mismatch")
    annotations = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    licenses = {item["id"]: item for item in annotations["licenses"]}
    images = {}
    for item in annotations["images"]:
        identifier = item["id"]
        if type(identifier) is not int or identifier < 0 or identifier in images:
            raise ValueError("image IDs must be unique nonnegative integers")
        if item["file_name"] != f"{identifier:012d}.jpg":
            raise ValueError("expected canonical COCO val2017 image filenames")
        images[identifier] = item
    captions = {identifier: [] for identifier in images}
    caption_ids = set()
    for item in annotations["annotations"]:
        identifier = item["id"]
        if type(identifier) is not int or identifier in caption_ids:
            raise ValueError("caption IDs must be unique integers")
        caption_ids.add(identifier)
        if item["image_id"] not in images or not item["caption"].strip():
            raise ValueError("captions must reference an image and contain text")
        captions[item["image_id"]].append({"id": identifier, "text": item["caption"].strip()})
    selected = []
    excluded_ids = set(excluded_ids)
    for identifier, item in sorted(images.items()):
        if identifier in excluded_ids:
            continue
        if item["license"] not in ALLOWED_LICENSES or len(captions[identifier]) < 5:
            continue
        license_record = licenses[item["license"]]
        _check_license(license_record)
        selected.append(
            {
                "id": identifier,
                "file_name": item["file_name"],
                "source_url": f"{COCO_STORAGE_URL}/val2017/{item['file_name']}",
                "flickr_url": item.get("flickr_url", ""),
                "license": license_record,
                "captions": sorted(captions[identifier], key=lambda caption: caption["id"]),
            }
        )
        if len(selected) == limit:
            break
    if len(selected) != limit:
        raise ValueError("not enough images with eligible licenses and at least five captions")
    return selected, actual_hash


def image_path(root, file_name):
    root = Path(root).resolve()
    path = (root / file_name).resolve()
    if path.parent != root or path.suffix != ".jpg":
        raise ValueError("image path must stay directly inside the image directory")
    return path


def build_manifest(annotation_path, image_root, limit=50, expected_sha256=None,
                   excluded_ids=(), excluded_hashes=()):
    selected, annotation_hash = select_images(annotation_path, limit, expected_sha256, excluded_ids)
    hashes = set()
    for record in selected:
        record["sha256"] = sha256_file(image_path(image_root, record["file_name"]))
        if record["sha256"] in hashes or record["sha256"] in excluded_hashes:
            raise ValueError("duplicate image content or overlap with protected gallery")
        hashes.add(record["sha256"])
    return {
        "schema_version": 1,
        "dataset": "COCO 2017 validation captions",
        "purpose": "frozen evaluation gallery only; not a training split",
        "annotation_source": ANNOTATIONS_URL,
        "annotation_sha256": annotation_hash,
        "annotation_license": "CC BY 4.0",
        "terms_url": TERMS_URL,
        "selection": {
            "order": "ascending image ID",
            "count": limit,
            "image_license_ids": sorted(ALLOWED_LICENSES),
        },
        "images": selected,
    }


def load_manifest(manifest_path, image_root):
    """Verify cached bytes and return image paths, captions and relevance in fixed order."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != 1
        or manifest.get("dataset") != "COCO 2017 validation captions"
    ):
        raise ValueError("unsupported manifest")
    records = manifest["images"]
    if len(records) < 2 or len(records) != manifest["selection"]["count"]:
        raise ValueError("manifest image count mismatch")
    paths, texts, owners = [], [], []
    ids, hashes, caption_ids = set(), set(), set()
    for index, record in enumerate(records):
        identifier = record["id"]
        if type(identifier) is not int or identifier < 0 or identifier in ids:
            raise ValueError("manifest image IDs must be unique nonnegative integers")
        if record["file_name"] != f"{identifier:012d}.jpg":
            raise ValueError("manifest filename does not match image ID")
        ids.add(identifier)
        _check_license(record["license"])
        path = image_path(image_root, record["file_name"])
        digest = sha256_file(path)
        if digest != record["sha256"] or digest in hashes:
            raise ValueError("image hash mismatch or duplicate image content")
        hashes.add(digest)
        paths.append(path)
        if len(record["captions"]) < 5:
            raise ValueError("each image must retain at least five captions")
        for caption in record["captions"]:
            if caption["id"] in caption_ids or not caption["text"].strip():
                raise ValueError("duplicate caption ID or empty caption")
            caption_ids.add(caption["id"])
            texts.append(caption["text"])
            owners.append(index)
    if [record["id"] for record in records] != sorted(ids):
        raise ValueError("manifest image order must be ascending ID")
    relevance = np.arange(len(paths))[:, None] == np.asarray(owners)[None, :]
    return manifest, paths, texts, relevance
