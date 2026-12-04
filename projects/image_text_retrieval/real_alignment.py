"""Fit one image projection on frozen CLIP features from a separate COCO pool."""

import argparse
import json
from pathlib import Path
import platform

import numpy as np

from .alignment_training import contrastive_loss_and_gradient, normalize
from .coco import load_manifest, sha256_file
from .evaluate import evaluate_bidirectional, flatten_metrics
from .real_retrieval import ClipEncoder


def grouped_splits(manifest, validation_count=10, test_count=10, seed=42):
    """Keep every image's captions together; reject exact repeated text across groups."""
    records = manifest["images"]
    if (type(validation_count) is not int or type(test_count) is not int
            or min(validation_count, test_count) < 2
            or len(records) - validation_count - test_count < 2):
        raise ValueError("each split needs at least two images")
    order = np.random.default_rng(seed).permutation(len(records))
    train_end = len(records) - validation_count - test_count
    parts = np.split(order, [train_end, train_end + validation_count])
    splits = dict(zip(("train", "validation", "test"), (np.sort(p) for p in parts)))
    seen = {}
    for name, indices in splits.items():
        for index in indices:
            for caption in records[index]["captions"]:
                key = " ".join(caption["text"].casefold().split())
                if key in seen and seen[key] != name:
                    raise ValueError("duplicate caption text crosses splits; curate a new pool")
                seen[key] = name
    return splits


def split_features(x, text, relevance, indices):
    columns = np.flatnonzero(relevance[indices].any(axis=0))
    return x[indices], text[columns], relevance[np.ix_(indices, columns)]


def fit_multi_positive(train, validation, steps=50, learning_rate=0.01, temperature=0.2):
    """Only train/validation arrays enter selection, never held-out test features."""
    if type(steps) is not int or steps < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("use positive integer steps and a finite positive learning rate")
    if train[0].shape[1] != train[1].shape[1]:
        raise ValueError("identity baseline requires equal image/text dimensions")
    initial = np.eye(train[0].shape[1])
    weight, best = initial.copy(), initial.copy()
    best_loss, selected_step = float("inf"), 0
    history = []
    for step in range(steps + 1):
        train_loss, gradient = contrastive_loss_and_gradient(
            train[0], train[1], weight, temperature, train[2])
        validation_loss, _ = contrastive_loss_and_gradient(
            validation[0], validation[1], weight, temperature, validation[2])
        if not np.isfinite(train_loss) or not np.isfinite(validation_loss):
            raise ValueError("nonfinite loss")
        history.append(dict(step=step, train_loss=train_loss, validation_loss=validation_loss))
        if validation_loss < best_loss:
            best_loss, selected_step, best = validation_loss, step, weight.copy()
        if step < steps:
            weight -= learning_rate * gradient
    return initial, best, selected_step, history


def train_and_evaluate(x, text, relevance, splits, steps=50, learning_rate=0.01, temperature=0.2):
    x, text = normalize(np.asarray(x, dtype=float)), normalize(np.asarray(text, dtype=float))
    relevance = np.asarray(relevance)
    if (relevance.shape != (len(x), len(text)) or not np.isin(relevance, [0, 1]).all()
            or not np.all(relevance.sum(axis=0) == 1) or not np.all(relevance.sum(axis=1) >= 1)):
        raise ValueError("each caption must belong to one image and each image needs a caption")
    relevance = relevance.astype(bool)
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("provide train, validation and test")
    all_indices = np.concatenate(list(splits.values()))
    if (all_indices.dtype.kind not in "iu" or len(all_indices) != len(x)
            or not np.array_equal(np.sort(all_indices), np.arange(len(x)))
            or any(len(ids) < 2 for ids in splits.values())):
        raise ValueError("splits must partition image indices without overlap")
    train = split_features(x, text, relevance, splits["train"])
    validation = split_features(x, text, relevance, splits["validation"])
    initial, best, selected_step, history = fit_multi_positive(
        train, validation, steps, learning_rate, temperature)
    # Test rows and their caption gallery are used only after checkpoint selection.
    test_x, test_text, positives = split_features(x, text, relevance, splits["test"])
    metrics, rankings = {}, {}
    for name, weight in (("identity_baseline", initial), ("validation_selected", best)):
        scores = normalize(test_x @ weight) @ test_text.T
        evaluation = evaluate_bidirectional(scores, positives)
        metrics[name] = flatten_metrics(evaluation)
        rankings[name] = {direction: {
            "candidate_indices": result.ranked_candidate_indices.tolist(),
            "first_relevant_ranks": result.first_relevant_ranks.tolist(),
        } for direction, result in evaluation.items()}
    return {
        "selected_step": selected_step, "history": history, "test_metrics": metrics,
        "test_rankings": rankings,
        "trainable_parameters": int(best.size),
        "parameter_change_norm": float(np.linalg.norm(best - initial)),
        "config": dict(steps=steps, learning_rate=learning_rate, temperature=temperature),
        "selection_rule": "minimum validation symmetric multi-positive CE; step zero eligible",
        "gallery": "each split uses only its own images and all associated captions",
        "split_counts": {name: {"images": len(indices),
            "captions": int(relevance[indices].any(axis=0).sum())}
            for name, indices in splits.items()},
    }, best


def verify_pool(manifest, protected, protected_path):
    if manifest.get("protected_manifest_sha256") != sha256_file(protected_path):
        raise ValueError("pool must be prepared against this protected manifest")
    for field in ("id", "sha256"):
        if {r[field] for r in manifest["images"]} & {r[field] for r in protected["images"]}:
            raise ValueError("pool overlaps protected gallery")
    caption_ids = {c["id"] for r in protected["images"] for c in r["captions"]}
    if any(c["id"] in caption_ids for r in manifest["images"] for c in r["captions"]):
        raise ValueError("pool overlaps protected caption IDs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protected-manifest", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-count", type=int, default=10)
    parser.add_argument("--test-count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--allow-model-download", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("choose a new output directory")
    protected, _, _, _ = load_manifest(args.protected_manifest, args.images_dir)
    manifest, paths, captions, relevance = load_manifest(args.manifest, args.images_dir)
    verify_pool(manifest, protected, args.protected_manifest)
    splits = grouped_splits(manifest, args.validation_count, args.test_count, args.seed)
    encoder = ClipEncoder(allow_download=args.allow_model_download)
    x, text, timing = encoder.encode(paths, captions, args.batch_size)
    report, weight = train_and_evaluate(x, text, relevance, splits,
                                       args.steps, args.learning_rate, args.temperature)
    report.update(schema_version=1, task="frozen CLIP features; train image projection only",
        manifest_sha256=sha256_file(args.manifest),
        protected_manifest_sha256=sha256_file(args.protected_manifest),
        encoder=encoder.metadata, encoding_timing=timing,
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        seed=args.seed,
        test_caption_ids=[caption["id"] for i in splits["test"]
                          for caption in manifest["images"][i]["captions"]],
        split_image_ids={name: [manifest["images"][i]["id"] for i in ids]
                         for name, ids in splits.items()},
        limits=["small separate COCO pool, not an official benchmark",
                "no near-duplicate detector; pretraining overlap unknown",
                "no generation or device benchmark; improvement not guaranteed"])
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez(args.output_dir / "features.npz", images=x, texts=text, relevance=relevance,
             **splits)
    np.savez(args.output_dir / "selected_weight.npz", weight=weight)
    report["features_sha256"] = sha256_file(args.output_dir / "features.npz")
    report["weights_sha256"] = sha256_file(args.output_dir / "selected_weight.npz")
    with (args.output_dir / "real_alignment.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
