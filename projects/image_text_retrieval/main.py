"""Run the offline image-text retrieval baselines and write artifacts."""

import argparse
import json
from pathlib import Path

from .data import build_dataset
from .encoders import (
    cosine_similarity_matrix,
    encode_captions,
    encode_images,
    inject_caption_mismatches,
    random_similarity_matrix,
)
from .error_analysis import hard_negative_margin, image_to_text_errors
from .evaluate import evaluate_bidirectional, flatten_metrics


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs"


def run_experiment(seed: int = 42, mismatch_count: int = 6) -> dict:
    """Evaluate random, coarse, full and pairing-corrupted retrieval baselines."""
    images, captions, relevance = build_dataset()
    full_image_embeddings = encode_images(images, include_shape=True)
    full_text_embeddings = encode_captions(captions, include_shape=True)
    coarse_image_embeddings = encode_images(images, include_shape=False)
    coarse_text_embeddings = encode_captions(captions, include_shape=False)
    mismatched_text_embeddings, mismatched_indices = inject_caption_mismatches(
        full_text_embeddings, captions, mismatch_count=mismatch_count
    )

    similarities = {
        "random": random_similarity_matrix(len(images), len(captions), seed=seed),
        "coarse_without_shape": cosine_similarity_matrix(
            coarse_image_embeddings, coarse_text_embeddings
        ),
        "full_attributes": cosine_similarity_matrix(
            full_image_embeddings, full_text_embeddings
        ),
        "full_with_pairing_errors": cosine_similarity_matrix(
            full_image_embeddings, mismatched_text_embeddings
        ),
    }
    baselines = {}
    for name, similarity in similarities.items():
        retrieval = evaluate_bidirectional(similarity, relevance)
        errors = image_to_text_errors(similarity, relevance, images, captions)
        baselines[name] = {
            "metrics": flatten_metrics(retrieval),
            "hard_negative_margin": hard_negative_margin(
                similarity, relevance, images, captions
            ),
            "image_to_text_error_count": len(errors),
            "image_to_text_error_examples": errors[:5],
        }

    return {
        "schema_version": 1,
        "data_kind": "synthetic_colored_shapes",
        "config": {
            "seed": seed,
            "mismatch_count": mismatch_count,
            "image_count": len(images),
            "caption_count": len(captions),
            "captions_per_image": 2,
        },
        "evaluation_contract": {
            "directions": ["image_to_text", "text_to_image"],
            "metrics": ["Recall@1", "Recall@5", "Recall@10", "MRR", "median_rank"],
            "relevance": "two captions per image; one image per caption",
            "tie_policy": "stable candidate order; ties require error inspection",
        },
        "images": images,
        "captions": captions,
        "relevance": relevance,
        "similarities": similarities,
        "mismatched_caption_indices": mismatched_indices,
        "baselines": baselines,
    }


def serializable_summary(result: dict) -> dict:
    """Remove image arrays and score matrices from the durable JSON report."""
    captions = result["captions"]
    return {
        "schema_version": result["schema_version"],
        "data_kind": result["data_kind"],
        "config": result["config"],
        "evaluation_contract": result["evaluation_contract"],
        "mismatched_caption_ids": [
            captions[index].caption_id for index in result["mismatched_caption_indices"]
        ],
        "baselines": result["baselines"],
    }


def main() -> None:
    from .report import write_summary_figure

    parser = argparse.ArgumentParser(
        description="Run deterministic image-text retrieval evaluation baselines."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mismatch-count", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    result = run_experiment(seed=args.seed, mismatch_count=args.mismatch_count)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = write_summary_figure(result, args.output_dir)
    summary = serializable_summary(result)
    summary["artifacts"] = {"summary_figure": str(figure_path)}
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Metrics saved to: {metrics_path}")
    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()
