"""One text-to-image workflow across chapters 6–8; no language model called.

Compare stored projector weights and retrieval quality, not device deployment.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .alignment_training import normalize, prepare_data, run_experiment, score_split


def quantize_weight(weight):
    scale = float(max(np.max(np.abs(weight)) / 127, 1e-12))
    packed = np.clip(np.rint(weight / scale), -127, 127).astype(np.int8)
    return packed, scale


def benchmark(weight, visual, text, repeats=9):
    """Time projection, normalization, scores and stable ranking; no I/O or fitting."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    elapsed = []
    for index in range(repeats + 3):
        start = time.perf_counter()
        scores = normalize(visual @ weight) @ text.T
        np.argsort(-scores, axis=1, kind="stable")
        np.argsort(-scores.T, axis=1, kind="stable")
        duration = time.perf_counter() - start
        if index >= 3:
            elapsed.append(duration * 1000)
    return float(np.median(elapsed))


def adoption_decision(baseline, candidate, baseline_bytes, candidate_bytes):
    quality_ok = all(candidate[direction]["recall_at_1"] >= baseline[direction]["recall_at_1"]
                     for direction in ("image_to_text", "text_to_image"))
    storage_ok = candidate_bytes <= baseline_bytes / 4
    return {"quality_ok": quality_ok, "storage_ok": storage_ok,
            "adopt": quality_ok and storage_ok,
            "rule": "validation Recall@1 in neither direction decreases; stored weights <=25% of baseline"}


def run_comparison(seed=42, repeats=9):
    training, _, _ = run_experiment(seed=seed)
    visual, text, relevance, splits, images, captions = prepare_data(seed)
    weight = np.asarray(training["selected_weight"])
    packed, scale = quantize_weight(weight)
    # NumPy uses a dequantized float64 copy, not an integer matmul kernel.
    candidate = packed.astype(np.float64) * scale
    configs = {"float64_baseline": (weight, weight.nbytes),
               "int8_stored_float64_runtime": (candidate, packed.nbytes + np.asarray(scale).nbytes)}
    reports = {}
    for name, (runtime_weight, stored_bytes) in configs.items():
        scores = normalize(visual @ runtime_weight) @ text.T
        reports[name] = {"stored_weight_bytes": stored_bytes,
                         "runtime_weight_array_bytes": runtime_weight.nbytes,
                         "warm_batch_median_ms": benchmark(runtime_weight, visual, text, repeats),
                         "validation": score_split(scores, relevance, splits["validation"], images, captions),
                         "test": score_split(scores, relevance, splits["test"], images, captions),
                         "weight_error_norm": float(np.linalg.norm(runtime_weight - weight))}
    base, compact = reports.values()
    decision = adoption_decision(base["validation"], compact["validation"],
                                 base["stored_weight_bytes"], compact["stored_weight_bytes"])
    selected = "int8_stored_float64_runtime" if decision["adopt"] else "float64_baseline"
    # One held-out description and actual ranked image IDs make the app output inspectable.
    query_index = 2 * int(splits["test"][0])
    selected_weight = configs[selected][0]
    scores = normalize(visual @ selected_weight) @ text[query_index]
    ranked = np.argsort(-scores, kind="stable")
    return {"task": "fixed-vocabulary description to ranked synthetic images; no LLM",
            "seed": seed, "model": "frozen rule features plus validation-selected 8x8 projector",
            "weights": {"baseline_float64": weight.tolist(), "candidate_int8": packed.tolist(),
                        "candidate_scale": scale},
            "selected_training_step": training["selected_step"],
            "split_image_ids": training["split_image_ids"], "configs": reports,
            "selection": decision, "selected_config": selected,
            "request_example": {"query": captions[query_index].text,
                                "expected_image_id": captions[query_index].image_id,
                                "returned_image_ids": [images[i].image_id for i in ranked[:3]]},
            "timing_scope": "18 image projections + 18x36 scores + stable ranking in both directions; 3 warmups; median",
            "excluded": ["feature extraction", "training", "dequantization", "I/O", "LLM generation", "device peak memory", "power"],
            "environment": {"numpy": np.__version__, "python": platform.python_version(),
                            "platform": platform.platform(), "processor": platform.processor(), "repeats": repeats},
            "rollback": "if the fixed validation quality gate fails, restore the float64 baseline; recheck before version changes"}


def plot_comparison(report, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    configs = list(report["configs"].values())
    names = ["float64", "int8 stored\nfloat64 runtime"]
    axes[0].bar(names, [c["stored_weight_bytes"] for c in configs])
    axes[0].set(title="Stored projector only", ylabel="Bytes")
    for direction, offset in (("image_to_text", -0.17), ("text_to_image", 0.17)):
        axes[1].bar(np.arange(2) + offset, [c["test"][direction]["recall_at_1"] for c in configs],
                    width=0.34, label=direction)
    axes[1].set_xticks(range(2), names)
    axes[1].set(title="Same held-out queries / galleries", ylabel="Test Recall@1", ylim=(0, 1.2))
    axes[1].legend(fontsize=8)
    axes[2].bar(names, [c["warm_batch_median_ms"] for c in configs])
    axes[2].set(title="Local NumPy batch; not LLM latency", ylabel="Median milliseconds")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "outputs/system_comparison")
    parser.add_argument("--figure-path", type=Path, default=Path("assets/ch08_retrieval_system_comparison.png"))
    args = parser.parse_args()
    report = run_comparison()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez(args.output_dir / "weights.npz",
             baseline=np.asarray(report["weights"]["baseline_float64"], dtype=np.float64),
             candidate=np.asarray(report["weights"]["candidate_int8"], dtype=np.int8),
             scale=np.asarray(report["weights"]["candidate_scale"], dtype=np.float64))
    plot_comparison(report, args.figure_path)
    print(report["request_example"])
    print(report["selected_config"], report["selection"])
    for name, record in report["configs"].items():
        print(name, record["stored_weight_bytes"], "bytes;", record["warm_batch_median_ms"], "ms")


if __name__ == "__main__":
    main()
