"""Train-only audio prototypes, validation selection and held-out class retrieval."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.signal import resample_poly

from projects.retrieval_metrics import evaluate_bidirectional, flatten_metrics
from .compression import pool_time
from .esc10 import CATEGORY_TARGETS, build_manifest, read_pcm16, sha256_file, verify_manifest
from .main import DEFAULT_OUTPUT_DIR, DIRECTIONS


CLASSES = tuple(CATEGORY_TARGETS)
CLASS_PHRASES = ("a dog", "rain", "a ticking clock", "a chainsaw")
TEXTS = tuple({"category": category, "text": template.format(phrase)}
              for category, phrase in zip(CLASSES, CLASS_PHRASES)
              for template in ("the sound of {}", "a recording of {}"))
CONFIGS = (("global_log_band_energy", 1), ("temporal_log_band_energy", 8))


def extract_features(waveform: np.ndarray, time_bins: int = 1) -> np.ndarray:
    """Anti-alias 44.1→16 kHz; log power in 32 bands, pooled over time."""
    waveform = np.asarray(waveform, dtype=float)
    if waveform.ndim != 1 or waveform.size != 220500 or not np.isfinite(waveform).all():
        raise ValueError("expected finite, five-second mono waveform at 44100 Hz")
    audio = resample_poly(waveform, 160, 441)
    frames = np.lib.stride_tricks.sliding_window_view(audio, 400)[::160]
    window = np.hanning(400)
    power = np.abs(np.fft.rfft(frames * window, n=512, axis=1)) ** 2 / np.sum(window**2)
    frequencies = np.fft.rfftfreq(512, 1 / 16000)
    edges = np.linspace(0, 8000, 33)
    bands = []
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (frequencies >= low) & (frequencies < high)
        if index == 31:
            mask |= frequencies == 8000
        bands.append(np.log10(np.maximum(power[:, mask].mean(axis=1), 1e-10)))
    return pool_time(np.array(bands), time_bins).ravel()


@dataclass(frozen=True)
class PrototypeModel:
    mean: np.ndarray
    scale: np.ndarray
    prototypes: np.ndarray

    def score(self, features):
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.mean.size:
            raise ValueError("feature dimensions do not match fitted model")
        if not np.isfinite(features).all():
            raise ValueError("features must be finite")
        normalized = (features - self.mean) / self.scale
        return -np.mean((normalized[:, None, :] - self.prototypes[None, :, :]) ** 2, axis=2)

    def to_dict(self):
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "prototypes": self.prototypes.tolist()}


def fit_prototypes(features: np.ndarray, labels: np.ndarray) -> PrototypeModel:
    """Fit both scaler and centroids using the supplied training rows only."""
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels)
    if (features.ndim != 2 or features.shape[0] != labels.size
            or features.shape[1] == 0 or not np.isfinite(features).all()
            or labels.ndim != 1 or set(labels.tolist()) != set(range(len(CLASSES)))):
        raise ValueError("finite training features must contain all four class labels")
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    normalized = (features - mean) / scale
    prototypes = np.array([normalized[labels == label].mean(axis=0) for label in range(4)])
    for array in (mean, scale, prototypes):
        array.setflags(write=False)
    return PrototypeModel(mean, scale, prototypes)


def classification_metrics(scores, labels):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    if (scores.shape != (labels.size, 4) or labels.ndim != 1
            or not np.isfinite(scores).all() or labels.size == 0
            or not set(labels.tolist()).issubset(range(4))):
        raise ValueError("expected four finite class scores per labeled query")
    predicted = np.argmax(scores, axis=1)
    confusion = np.zeros((4, 4), dtype=int)
    np.add.at(confusion, (labels, predicted), 1)
    true_positive = np.diag(confusion)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * true_positive, denominator,
                   out=np.zeros(4, dtype=float), where=denominator > 0)
    return {"accuracy": float(np.mean(predicted == labels)), "macro_f1": float(f1.mean()),
            "confusion_matrix": confusion.tolist(), "predictions": predicted.tolist()}


def evaluate_class_retrieval(class_scores, labels):
    """Class phrases share scores; every same-class clip is a relevant candidate."""
    labels = np.asarray(labels)
    classification = classification_metrics(class_scores, labels)
    text_classes = np.repeat(np.arange(4), 2)
    similarity = np.asarray(class_scores)[:, text_classes]
    relevance = labels[:, None] == text_classes[None, :]
    retrieval = evaluate_bidirectional(similarity, relevance, recall_ks=(1, 3),
                                       direction_names=DIRECTIONS)
    return {"classification": classification, "retrieval": flatten_metrics(retrieval),
            "class_scores": np.asarray(class_scores).tolist(),
            "relevance": relevance.tolist()}


def run_baseline(dataset_root: Path, manifest_path: Path, allow_inspection=False) -> dict:
    """Verify frozen inputs, select by validation macro F1, then evaluate test once."""
    dataset_root = Path(dataset_root).resolve()
    manifest_path = Path(manifest_path)
    frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
    profile = frozen.get("validation_profile")
    if profile not in ("complete", "inspection_only"):
        raise ValueError("unsupported manifest profile")
    if profile == "inspection_only" and not allow_inspection:
        raise ValueError("inspection manifest requires explicit --allow-inspection")
    actual = build_manifest(dataset_root, frozen["declared_upstream_revision"],
                            require_complete=profile == "complete")
    verify_manifest(actual, frozen)
    splits = {split: [row for row in frozen["records"] if row["split"] == split]
              for split in ("train", "validation", "test")}
    for split, rows in splits.items():
        if {row["category"] for row in rows} != set(CLASSES):
            raise ValueError(f"{split} must contain all four categories")

    def labels(rows):
        return np.array([CLASSES.index(row["category"]) for row in rows])

    def features(rows, bins):
        result = []
        for row in rows:
            path = dataset_root / row["relative_path"]
            if sha256_file(path) != row["sha256"]:
                raise ValueError(f"audio changed after validation: {row['filename']}")
            waveform, _ = read_pcm16(path)
            result.append(extract_features(waveform, bins))
        return np.array(result)

    candidates = []
    models = []
    for name, bins in CONFIGS:
        model = fit_prototypes(features(splits["train"], bins), labels(splits["train"]))
        scores = model.score(features(splits["validation"], bins))
        metrics = classification_metrics(scores, labels(splits["validation"]))
        candidates.append({"name": name, "time_bins": bins, "validation": metrics})
        models.append(model)
    selected = max(range(len(candidates)),
                   key=lambda index: candidates[index]["validation"]["macro_f1"])
    chosen = candidates[selected]
    model = models[selected]
    # Only the chosen feature configuration is evaluated on the test recordings.
    test_features = features(splits["test"], chosen["time_bins"])
    test_labels = labels(splits["test"])
    test_scores = model.score(test_features)
    random_scores = np.random.default_rng(42).normal(size=(len(test_labels), 4))
    predictions = np.argmax(test_scores, axis=1)
    return {
        "schema_version": 1, "data_kind": "local_esc10_class_prototype_baseline",
        "validation_profile": profile, "manifest_sha256": sha256_file(manifest_path),
        "declared_upstream_revision": frozen["declared_upstream_revision"],
        "classes": list(CLASSES), "texts": list(TEXTS),
        "split_filenames": {split: [row["filename"] for row in rows]
                            for split, rows in splits.items()},
        "selection": {"criterion": "validation macro_f1; ties prefer earlier config",
                      "candidates": candidates, "selected_name": chosen["name"]},
        "frozen_model": {"time_bins": chosen["time_bins"], **model.to_dict()},
        "test": {
            "labels": test_labels.tolist(),
            "selected": evaluate_class_retrieval(test_scores, test_labels),
            "random": evaluate_class_retrieval(random_scores, test_labels),
            "errors": [
                {"filename": row["filename"], "expected_category": row["category"],
                 "predicted_category": CLASSES[int(predicted)]}
                for row, predicted, expected in zip(splits["test"], predictions, test_labels)
                if predicted != expected
            ],
        },
        "feature_bytes_per_test_clip": int(test_features[0].nbytes),
        "contract": {
            "preprocessing": "44100 to 16000 Hz resample_poly(160,441); 400-sample Hann; "
                             "160 hop; 512 FFT; 32 linear bands; log10 power floor 1e-10",
            "text_mapping": "class scores copied to two fixed class phrases; no text encoder",
            "training": "scaler and four centroids fit on folds 1-3 only; no refit after selection",
            "test": "fold 5; only validation-selected model plus seeded random class scores",
            "ranking": "Recall@K is query hit rate; stable candidate-order ties; "
                       "mAP uses all positives",
            "limits": "class-level supervised matching; not zero-shot or instance captions",
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "real_baseline.json")
    parser.add_argument("--allow-inspection", action="store_true")
    args = parser.parse_args()
    try:
        if (args.output.resolve().is_relative_to(args.dataset_root.resolve())
                or args.output.resolve() == args.manifest.resolve()):
            raise ValueError("output must not overwrite dataset files or the frozen manifest")
        result = run_baseline(args.dataset_root, args.manifest, args.allow_inspection)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"ESC-10 baseline failed: {error}\n")
    print(f"Saved {result['validation_profile']} class-matching report to {args.output}")


if __name__ == "__main__":
    main()
