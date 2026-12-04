"""实验 5.6：用合成候选说明多指标评估与不确定性。

候选名称和全部数值均为教学用假设，不对应真实模型或排行榜。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_PATH = Path("assets/ch05_benchmark_comparison.png")


def run_experiment():
    candidates = ["Candidate A", "Candidate B", "Candidate C"]
    metrics = {
        "Task success": np.array([82, 78, 84], dtype=float),
        "Factuality": np.array([74, 83, 76], dtype=float),
        "Instruction fit": np.array([86, 80, 79], dtype=float),
    }
    confidence_half_width = np.array([3.0, 2.5, 4.0], dtype=float)
    latency_ms = np.array([420, 260, 610], dtype=float)
    fixed_load_cost = np.array([1.8, 1.2, 2.1], dtype=float)
    failure_rate = np.array([12, 15, 10], dtype=float)
    return {
        "candidates": candidates,
        "metrics": metrics,
        "confidence_half_width": confidence_half_width,
        "latency_ms": latency_ms,
        "fixed_load_cost": fixed_load_cost,
        "failure_rate": failure_rate,
    }


def plot_results(result, output_path=OUTPUT_PATH):
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    fig.suptitle(
        "Illustrative Comparison — Quality, Uncertainty, Latency, and Cost",
        fontsize=14,
        fontweight="bold",
    )

    x = np.arange(len(result["candidates"]))
    width = 0.24
    for offset, (name, scores) in enumerate(result["metrics"].items()):
        axes[0].bar(x + (offset - 1) * width, scores, width, label=name)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(result["candidates"])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Synthetic score")
    axes[0].set_title("Metric choice changes the ranking")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.2)

    task_scores = result["metrics"]["Task success"]
    axes[1].errorbar(
        result["latency_ms"],
        task_scores,
        yerr=result["confidence_half_width"],
        fmt="o",
        markersize=9,
        capsize=5,
        color="#1565C0",
    )
    for name, latency, score in zip(result["candidates"], result["latency_ms"], task_scores):
        axes[1].annotate(name, (latency, score), xytext=(6, 6), textcoords="offset points")
    axes[1].set_xlabel("End-to-end latency (ms, synthetic)")
    axes[1].set_ylabel("Task success with interval")
    axes[1].set_title("Quality, uncertainty, and latency")
    axes[1].grid(True, alpha=0.2)

    axes[2].scatter(
        result["fixed_load_cost"],
        result["failure_rate"],
        s=120,
        color=["#1565C0", "#2E7D32", "#E65100"],
    )
    for name, cost, failure in zip(
        result["candidates"], result["fixed_load_cost"], result["failure_rate"]
    ):
        axes[2].annotate(name, (cost, failure), xytext=(6, 6), textcoords="offset points")
    axes[2].set_xlabel("Fixed-load cost (relative, synthetic)")
    axes[2].set_ylabel("Failure rate (%)")
    axes[2].set_title("Operational evidence changes the decision")
    axes[2].grid(True, alpha=0.2)

    fig.text(
        0.5,
        0.01,
        "Replace all values with a versioned task set, prompts, decoding settings, hardware conditions, and raw outputs.",
        ha="center",
        fontsize=9,
        color="#526076",
    )
    plt.tight_layout(rect=(0, 0.04, 1, 0.94))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    result = run_experiment()
    print("Synthetic candidates:", ", ".join(result["candidates"]))
    print(f"Saved: {plot_results(result)}")


if __name__ == "__main__":
    main()
