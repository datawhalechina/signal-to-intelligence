"""实验 5.4：LoRA 参数结构与低秩容量约束。

SVD 只分析人为构造的更新矩阵可表示性，不模拟 LoRA 训练。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize


OUTPUT_PATH = Path("assets/ch05_lora_visualization.png")


def best_low_rank_error(delta, rank):
    """计算给定矩阵的最佳 rank-r SVD 近似误差。"""
    u, singular_values, vt = np.linalg.svd(delta, full_matrices=False)
    approximation = (
        u[:, :rank] @ np.diag(singular_values[:rank]) @ vt[:rank, :]
    )
    error = np.linalg.norm(delta - approximation, "fro") / np.linalg.norm(delta, "fro")
    return approximation, float(error)


def run_experiment(seed=42):
    rng = np.random.RandomState(seed)
    d_in, d_out, true_rank = 64, 64, 4
    b_true = rng.randn(d_out, true_rank) * 0.3
    a_true = rng.randn(true_rank, d_in) * 0.3
    delta = b_true @ a_true

    ranks = np.array([1, 2, 4, 8, 16, 32])
    errors = np.array([best_low_rank_error(delta, int(rank))[1] for rank in ranks])
    parameter_counts = ranks * (d_in + d_out)
    full_parameter_count = d_in * d_out
    parameter_ratios = parameter_counts / full_parameter_count * 100
    return {
        "d_in": d_in,
        "d_out": d_out,
        "true_rank": true_rank,
        "delta": delta,
        "ranks": ranks,
        "errors": errors,
        "parameter_counts": parameter_counts,
        "parameter_ratios": parameter_ratios,
        "full_parameter_count": full_parameter_count,
    }


def plot_results(result, output_path=OUTPUT_PATH):
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle("LoRA: Parameter Structure and Toy Capacity Check", fontsize=14, fontweight="bold")

    d_show, rank_show = 8, 2
    rng = np.random.RandomState(7)
    b_show = rng.randn(d_show, rank_show)
    a_show = rng.randn(rank_show, d_show)
    delta_show = b_show @ a_show
    norm = Normalize(vmin=-2, vmax=2)
    axes[0].imshow(delta_show, cmap="RdBu_r", norm=norm)
    axes[0].set_title(f"ΔW = B A\n({d_show}×{d_show}) = ({d_show}×{rank_show})({rank_show}×{d_show})")
    axes[0].set_xlabel("LoRA learns the update, while W₀ stays frozen")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    axes[1].plot(result["ranks"], result["errors"] * 100, "o-", color="#C62828")
    axes[1].axvline(result["true_rank"], color="#2E7D32", linestyle="--", label="constructed rank")
    axes[1].set_xlabel("Allowed rank")
    axes[1].set_ylabel("Best SVD approximation error (%)")
    axes[1].set_title("Best rank-r approximation\nof a constructed update")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=9)

    axes[2].bar(
        [str(rank) for rank in result["ranks"]],
        result["parameter_ratios"],
        color="#1565C0",
    )
    axes[2].set_xlabel("Rank")
    axes[2].set_ylabel("Trainable params / full matrix (%)")
    axes[2].set_title(
        f"Parameter count for one {result['d_out']}×{result['d_in']} matrix"
    )
    axes[2].grid(True, axis="y", alpha=0.2)

    fig.text(
        0.5,
        0.01,
        "The SVD panel tests representational capacity of a constructed ΔW; it does not predict task quality or equivalence to full fine-tuning.",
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
    print("LoRA toy capacity check; this is not a training simulation")
    print(f"Saved: {plot_results(result)}")


if __name__ == "__main__":
    main()
