"""Evaluate a frozen COCO gallery with a pinned pretrained CLIP dual encoder."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import numpy as np

from .coco import load_manifest, sha256_file
from .encoders import cosine_similarity_matrix, random_similarity_matrix
from .evaluate import evaluate_bidirectional, flatten_metrics


MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "e4b57025458bf5454b0de44068e7cdce28218bc9"
ROOT = Path(__file__).resolve().parents[2]


class ClipEncoder:
    """CPU float32 inference; cached safetensors only unless explicitly allowed."""

    def __init__(self, allow_download=False, cache_dir=ROOT / "data/external/model-cache"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        options = dict(
            revision=MODEL_REVISION, cache_dir=str(cache_dir), local_files_only=not allow_download
        )
        self.processor = CLIPProcessor.from_pretrained(MODEL_ID, use_fast=False, **options)
        self.model = (
            CLIPModel.from_pretrained(
                MODEL_ID,
                use_safetensors=True,
                **options,
            )
            .to(device="cpu", dtype=torch.float32)
            .eval()
        )
        self.metadata = {
            "kind": "pretrained_clip_inference",
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "device": "cpu",
            "dtype": "float32",
            "processor": "checkpoint default RGB resize/crop and tokenizer; no text prompt",
            "processor_use_fast": False,
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "pillow": importlib.metadata.version("pillow"),
        }

    def encode(self, paths, captions, batch_size=8):
        from PIL import Image

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        torch = self.torch
        image_features, text_features = [], []
        start = time.perf_counter()
        with torch.inference_mode():
            for offset in range(0, len(paths), batch_size):
                images = []
                for path in paths[offset:offset + batch_size]:
                    with Image.open(path) as image:
                        images.append(image.convert("RGB"))
                inputs = self.processor(images=images, return_tensors="pt")
                output = self.model.get_image_features(**inputs)
                # Transformers 4 returns a tensor; newer versions may wrap pooled output.
                output = getattr(output, "pooler_output", output)
                image_features.append(output.cpu().numpy())
            image_seconds = time.perf_counter() - start
            start = time.perf_counter()
            for offset in range(0, len(captions), batch_size):
                inputs = self.processor(
                    text=captions[offset:offset + batch_size],
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                )
                if (
                    inputs["input_ids"].shape[1]
                    > self.model.config.text_config.max_position_embeddings
                ):
                    raise ValueError(
                        "caption exceeds checkpoint token limit; do not silently truncate"
                    )
                output = self.model.get_text_features(**inputs)
                output = getattr(output, "pooler_output", output)
                text_features.append(output.cpu().numpy())
        return (
            np.concatenate(image_features),
            np.concatenate(text_features),
            {
                "image_encoding_seconds": image_seconds,
                "text_encoding_seconds": time.perf_counter() - start,
                "scope": (
                    "one CPU pass including preprocessing; excludes model load and downloads; "
                    "not a latency benchmark"
                ),
            },
        )


def evaluate_embeddings(image_embeddings, text_embeddings, relevance, seed=42):
    """Same many-positive metrics as the synthetic and audio projects."""
    scores = cosine_similarity_matrix(image_embeddings, text_embeddings)
    if scores.shape != relevance.shape:
        raise ValueError("encoder row counts must match the frozen gallery")
    ranked = evaluate_bidirectional(scores, relevance)
    return (
        scores,
        ranked,
        {
            "pretrained_encoder": flatten_metrics(ranked),
            "random_scores": flatten_metrics(
                evaluate_bidirectional(
                    random_similarity_matrix(*scores.shape, seed=seed),
                    relevance,
                )
            ),
        },
    )


def collect_errors(ranked, manifest, texts, relevance, limit=10):
    images = manifest["images"]
    result = {}
    for direction, evaluation in ranked.items():
        matrix = relevance if direction == "image_to_text" else relevance.T
        errors = []
        for query, order in enumerate(evaluation.ranked_candidate_indices):
            top = int(order[0])
            if matrix[query, top]:
                continue
            errors.append(
                {
                    "query_index": query,
                    "query": images[query]["id"] if direction == "image_to_text" else texts[query],
                    "top_candidate_index": top,
                    "top_candidate": texts[top]
                    if direction == "image_to_text"
                    else images[top]["id"],
                    "first_relevant_rank": int(evaluation.first_relevant_ranks[query]),
                }
            )
        result[direction] = {"count": len(errors), "examples": errors[:limit]}
    return result


def run_experiment(manifest_path, image_root, encoder, batch_size=8, seed=42):
    manifest, paths, texts, relevance = load_manifest(manifest_path, image_root)
    images, captions, timing = encoder.encode(paths, texts, batch_size)
    scores, ranked, baselines = evaluate_embeddings(images, captions, relevance, seed)
    return {
        "schema_version": 1,
        "task": "fixed-gallery image-text retrieval; no training or generation",
        "manifest_sha256": sha256_file(manifest_path),
        "annotation_sha256": manifest["annotation_sha256"],
        "dataset": manifest["dataset"],
        "selection": manifest["selection"],
        "encoder": encoder.metadata,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "config": {
            "seed": seed,
            "batch_size": batch_size,
            "image_count": len(paths),
            "caption_count": len(texts),
        },
        "evaluation_contract": {
            "relevance": "COCO annotated image ID; all retained captions are positives",
            "ties": "stable candidate order",
            "gallery": (
                "all selected images and all their captions; no training or validation tuning"
            ),
            "limits": [
                "small license-filtered subset, not an official COCO benchmark",
                "unannotated semantic matches may be false negatives",
                "pretraining overlap is unknown; not evidence of unseen-data generalization",
            ],
        },
        "baselines": baselines,
        "errors": collect_errors(ranked, manifest, texts, relevance),
        "timing": timing,
        "arrays": {
            "image_embedding_shape": list(images.shape),
            "text_embedding_shape": list(captions.shape),
            "similarity_shape": list(scores.shape),
        },
        "image_ids": [record["id"] for record in manifest["images"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/external/model-cache")
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).parent / "outputs/coco_clip"
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    output = args.output_dir / "real_retrieval.json"
    if output.exists():
        raise FileExistsError("choose a new output directory to preserve the previous run")
    # Validate data before loading hundreds of MB of optional model weights.
    load_manifest(args.manifest, args.images_dir)
    encoder = ClipEncoder(args.allow_model_download, args.cache_dir)
    report = run_experiment(args.manifest, args.images_dir, encoder, args.batch_size, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps(report["baselines"], indent=2))
    print(f"Report saved to {output}")


if __name__ == "__main__":
    main()
