"""Measure temporal pooling quality and array storage on synthetic audio."""

import argparse
from dataclasses import replace
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from projects.retrieval_metrics import evaluate_bidirectional, flatten_metrics
from .data import build_dataset, synthesize_event
from .encoders import stft_magnitude, encode_captions, cosine_similarity_matrix
from .main import DEFAULT_OUTPUT_DIR, DIRECTIONS


def pool_time(magnitude: np.ndarray, bins: int) -> np.ndarray:
    """Average adjacent STFT frames into a fixed number of temporal bins."""
    magnitude = np.asarray(magnitude, dtype=float)
    if magnitude.ndim != 2 or not 1 <= bins <= magnitude.shape[1]:
        raise ValueError("bins must be between one and the number of frames")
    return np.stack([chunk.mean(axis=1) for chunk in np.array_split(magnitude, bins, axis=1)],
                    axis=1)


def _normalize(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def run_compression(bins=(124, 32, 8, 1), repeats: int = 5) -> dict:
    """Keep inputs and prototype identities fixed; pool query and template alike."""
    if repeats < 1 or not bins:
        raise ValueError("requires positive repeats and at least one bin setting")
    records, captions, relevance = build_dataset()
    clean = [replace(record, waveform=synthesize_event(
        record.event, record.rate, record.timing, noise_std=0,
    )) for record in records]
    template_stfts = [stft_magnitude(record.waveform) for record in clean]
    text = encode_captions(captions)
    prototype_attributes = text[::2]
    rows = []
    for count in bins:
        prototypes = _normalize(np.array([
            pool_time(magnitude, count).ravel() for magnitude in template_stfts
        ]))

        def encode_batch():
            features = _normalize(np.array([
                pool_time(stft_magnitude(record.waveform), count).ravel()
                for record in records
            ]))
            predictions = np.argmax(features @ prototypes.T, axis=1)
            return features, predictions

        encode_batch()  # Warm query-side work; template generation is outside the timer.
        durations = []
        for _ in range(repeats):
            start = perf_counter()
            features, predictions = encode_batch()
            durations.append(perf_counter() - start)
        scores = cosine_similarity_matrix(prototype_attributes[predictions], text)
        correct = predictions == np.arange(len(records))
        rows.append({
            "time_bins": count,
            "feature_shape_per_clip": [template_stfts[0].shape[0], count],
            "dtype": str(features.dtype),
            "feature_bytes_per_clip": int(features[0].nbytes),
            "template_bank_bytes": int(prototypes.nbytes),
            "attribute_accuracy": float(correct.mean()),
            "metrics": flatten_metrics(evaluate_bidirectional(
                scores, relevance, direction_names=DIRECTIONS,
            )),
            "warm_batch_ms_median": float(np.median(durations) * 1000),
            "batch_size": len(records),
            "errors": [
                {"audio_id": record.audio_id,
                 "predicted_template": records[int(index)].audio_id}
                for record, index, ok in zip(records, predictions, correct) if not ok
            ],
        })
    return {
        "data_kind": "synthetic_audio_temporal_pooling",
        "contract": {
            "input": "12 fixed noisy two-second clips, 8000 Hz; 24 fixed captions",
            "pooling": "adjacent frame mean; same pooling applied to clean prototypes",
            "timing": "warm local batch STFT + pooling + normalization + template search",
            "excluded": "template generation, text encoding, retrieval, IO and LLM inference",
            "storage": "float64 feature and prototype array bytes, not peak memory",
            "repeats": repeats,
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "thread_environment": {name: os.environ.get(name) for name in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            )},
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    result = run_compression()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "compression_metrics.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for row in result["rows"]:
        print(f"bins={row['time_bins']}, bytes/clip={row['feature_bytes_per_clip']}, "
              f"accuracy={row['attribute_accuracy']:.3f}, "
              f"warm batch ms={row['warm_batch_ms_median']:.3f}")
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
