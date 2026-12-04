"""Pinned BLIP captioning on fixed COCO images, with one image-only degradation."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

from .coco import load_manifest, sha256_file


MODEL_ID = "Salesforce/blip-image-captioning-base"
MODEL_REVISION = "a0ad1e4f8184ed95d6f80053778ca5b33aa31f5f"
ROOT = Path(__file__).resolve().parents[2]
DECODE = dict(do_sample=False, num_beams=1, max_new_tokens=32, min_length=0)


def degraded_view(image, long_edge=32):
    """Reduce detail then restore canvas size; keep aspect ratio and use bicubic."""
    from PIL import Image

    if type(long_edge) is not int or long_edge < 1:
        raise ValueError("long_edge must be a positive integer")
    if min(image.size) < 1:
        raise ValueError("image dimensions must be positive")
    rgb = image.convert("RGB")
    scale = min(1.0, long_edge / max(rgb.size))
    small_size = tuple(max(1, int(side * scale)) for side in rgb.size)
    result = rgb.resize(small_size, Image.Resampling.BICUBIC).resize(
        rgb.size, Image.Resampling.BICUBIC)
    return result, small_size


def pixel_sha256(image):
    digest = hashlib.sha256(json.dumps([image.mode, image.size]).encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


class BlipCaptioner:
    """Frozen CPU float32 model; no reference captions or textual prompt provided."""

    def __init__(self, allow_download=False, cache_dir=ROOT / "data/external/model-cache"):
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        options = dict(revision=MODEL_REVISION, cache_dir=str(cache_dir),
                       local_files_only=not allow_download)
        self.torch = torch
        self.processor = BlipProcessor.from_pretrained(MODEL_ID, use_fast=False, **options)
        self.model = BlipForConditionalGeneration.from_pretrained(
            MODEL_ID, use_safetensors=True, **options).to(device="cpu", dtype=torch.float32).eval()
        self.metadata = dict(model_id=MODEL_ID, revision=MODEL_REVISION,
            device="cpu", dtype="float32", batch_size=1, processor_use_fast=False,
            prompt=None, decode=DECODE.copy(),
            model_generation_defaults=self.model.generation_config.to_dict(),
            decoder_generation_defaults=self.model.text_decoder.generation_config.to_dict(),
            decoder_special_tokens=dict(eos_token_id=self.model.config.text_config.sep_token_id,
                pad_token_id=self.model.config.text_config.pad_token_id,
                bos_token_id=self.model.config.text_config.bos_token_id),
            image_processor_config=self.processor.image_processor.to_dict(),
            torch=torch.__version__, transformers=importlib.metadata.version("transformers"),
            pillow=importlib.metadata.version("pillow"))

    def caption(self, image):
        start = time.perf_counter()
        inputs = self.processor(images=image, return_tensors="pt")
        with self.torch.inference_mode():
            tokens = self.model.generate(**inputs, **DECODE)
        caption = self.processor.decode(tokens[0], skip_special_tokens=True).strip()
        return dict(caption=caption, token_ids=tokens[0].cpu().tolist(),
                    model_input_shape=list(inputs["pixel_values"].shape),
                    seconds=time.perf_counter()-start)


def run_experiment(manifest_path, image_root, captioner, limit=10, long_edge=32,
                   save_degraded_dir=None):
    from PIL import Image

    manifest, paths, _, _ = load_manifest(manifest_path, image_root)
    if type(limit) is not int or not 1 <= limit <= len(paths):
        raise ValueError("limit must select at least one and no more than the verified gallery")
    if type(long_edge) is not int or long_edge < 1:
        raise ValueError("long_edge must be a positive integer")
    rows = []
    for record, path in zip(manifest["images"][:limit], paths[:limit]):
        with Image.open(path) as source:
            image = source.convert("RGB")
        degraded, small_size = degraded_view(image, long_edge)
        conditions = {}
        for name, view in (("original", image), ("low_detail", degraded)):
            prediction = captioner.caption(view)
            if (not isinstance(prediction.get("caption"), str)
                    or not prediction["caption"].strip()):
                raise ValueError("captioner must return nonempty text")
            conditions[name] = {**prediction, "pixel_sha256": pixel_sha256(view),
                                "input_size": list(view.size), "review_status": "not_reviewed"}
        if save_degraded_dir is not None:
            directory = Path(save_degraded_dir)
            directory.mkdir(parents=True, exist_ok=True)
            output = directory / f"{record['id']:012d}.png"
            with output.open("xb") as stream:
                degraded.save(stream, format="PNG")
            conditions["low_detail"]["saved_png_sha256"] = sha256_file(output)
        rows.append(dict(image_id=record["id"], file_name=record["file_name"],
            source_sha256=record["sha256"], references=record["captions"],
            reduced_size=list(small_size), conditions=conditions))
    return dict(schema_version=1, task="image caption generation; no training",
        manifest_sha256=sha256_file(manifest_path), model=captioner.metadata,
        environment=dict(python=platform.python_version()),
        selection=dict(rule="first image IDs in verified ascending manifest order", count=limit),
        transformation=dict(long_edge=long_edge, resize="bicubic, down then restore",
                            scope="reduce visual detail; not model quantization or token pruning"),
        observations=dict(changed_caption_count=sum(
            row["conditions"]["original"]["caption"] != row["conditions"]["low_detail"]["caption"]
            for row in rows), scope="string changes, not quality or hallucination rate"),
        timing_scope="serial preprocessing plus generation; excludes model load, no latency benchmark",
        limits=["checkpoint trained on COCO; not unseen-data generalization",
                "references are incomplete and are not passed to the model",
                "no automatic factuality score; manual review required"], samples=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--long-edge", type=int, default=32)
    parser.add_argument("--allow-model-download", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("choose a new output directory")
    _, paths, _, _ = load_manifest(args.manifest, args.images_dir)
    if not 1 <= args.limit <= len(paths) or args.long_edge < 1:
        parser.error("limit must fit the gallery and long-edge must be positive")
    captioner = BlipCaptioner(allow_download=args.allow_model_download)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = run_experiment(args.manifest, args.images_dir, captioner, args.limit,
                            args.long_edge, args.output_dir / "low_detail")
    with (args.output_dir / "captions.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["observations"], indent=2))
    print("Report:", args.output_dir / "captions.json")


if __name__ == "__main__":
    main()
