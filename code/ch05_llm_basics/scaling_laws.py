"""实验 5.1b：用合成数据说明幂律拟合与离散指标阈值。

本实验只演示两种统计现象，不复现任何真实模型或论文数据。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_PATH = Path("assets/ch05_scaling_laws.png")


def power_law(size, a, alpha, irreducible=0.0):
    """带可选不可约项的幂律曲线。"""
    size = np.asarray(size, dtype=float)
    return irreducible + a * size ** (-alpha)


def run_experiment(seed=42):
    """生成可复现的合成曲线。"""
    rng = np.random.RandomState(seed)
    scales = np.logspace(0, 3, 12)
    expected_loss = power_law(scales, a=2.1, alpha=0.18, irreducible=1.35)
    observed_loss = expected_loss + rng.normal(0.0, 0.025, scales.size)

    latent_quality = 1.0 / (1.0 + np.exp(-(np.log10(scales) - 1.45) * 2.4))
    item_thresholds = np.linspace(0.25, 0.85, 9)
    discrete_accuracy = np.array(
        [(quality >= item_thresholds).mean() for quality in latent_quality]
    )

    return {
        "scales": scales,
        "expected_loss": expected_loss,
        "observed_loss": observed_loss,
        "latent_quality": latent_quality,
        "discrete_accuracy": discrete_accuracy,
    }


def plot_results(result, output_path=OUTPUT_PATH):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Synthetic Mechanism Demo — Not Real Model Measurements",
        fontsize=14,
        fontweight="bold",
    )

    ax1 = axes[0]
    ax1.loglog(
        result["scales"],
        result["expected_loss"],
        color="#1565C0",
        linewidth=2.4,
        label="assumed power-law curve",
    )
    ax1.scatter(
        result["scales"],
        result["observed_loss"],
        color="#E65100",
        label="synthetic observations",
        zorder=3,
    )
    ax1.axhline(1.35, color="#64748B", linestyle="--", label="irreducible term")
    ax1.set_xlabel("Relative training scale (illustrative)")
    ax1.set_ylabel("Synthetic validation loss")
    ax1.set_title("A power law is an empirical fit\nwithin a measured range")
    ax1.grid(True, alpha=0.25, which="both")
    ax1.legend(fontsize=9)

    ax2 = axes[1]
    ax2.semilogx(
        result["scales"],
        result["latent_quality"] * 100,
        "o-",
        color="#1565C0",
        label="continuous latent score",
    )
    ax2.step(
        result["scales"],
        result["discrete_accuracy"] * 100,
        where="mid",
        color="#C62828",
        linewidth=2.2,
        label="thresholded item accuracy",
    )
    ax2.set_xlabel("Relative training scale (illustrative)")
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(-3, 103)
    ax2.set_title("A smooth change can look abrupt\nafter discrete scoring")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=9)

    fig.text(
        0.5,
        0.01,
        "All values are synthetic. Fit exponents and thresholds are not transferable to real models.",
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
    output_path = plot_results(result)
    print("Synthetic scaling-law mechanism demo")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
