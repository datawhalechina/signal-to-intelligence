"""
实验5.1c：自回归生成过程演示
对应章节：第5章 5.1 预训练
目标：在手工 logits 上对比单步采样分布，不运行模型或生成循环。
完整训练—预测—生成实验见 tiny_attention_lm.py。
"""

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_PATH = Path("assets/ch05_autoregressive_generation.png")
TOKENS = [
    "mat",
    "floor",
    "chair",
    "table",
    "roof",
    "bed",
    "ground",
    "sofa",
    "wall",
    "door",
]
LOGITS = np.array([3.2, 2.8, 2.1, 1.9, 0.8, 0.7, 0.6, 0.4, 0.2, 0.1])


def softmax(logits):
    shifted = logits - np.max(logits)
    exp_logits = np.exp(shifted)
    return exp_logits / exp_logits.sum()


def apply_temperature(logits, temperature):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return softmax(logits / temperature)


def top_k_filter(probs, k):
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(probs):
        raise ValueError("k must be between 1 and vocabulary size")
    filtered = np.zeros_like(probs)
    top_k_idx = np.argsort(probs)[-k:]
    filtered[top_k_idx] = probs[top_k_idx]
    filtered /= filtered.sum()
    return filtered


def top_p_filter(probs, p):
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    sorted_idx = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_idx]
    cutoff = np.searchsorted(np.cumsum(sorted_probs), p) + 1
    filtered = np.zeros_like(probs)
    filtered[sorted_idx[:cutoff]] = probs[sorted_idx[:cutoff]]
    filtered /= filtered.sum()
    return filtered


def run_experiment():
    probs_t02 = apply_temperature(LOGITS, 0.2)
    probs_t10 = apply_temperature(LOGITS, 1.0)
    probs_t20 = apply_temperature(LOGITS, 2.0)
    probs_topk = top_k_filter(probs_t10, k=3)
    probs_topp = top_p_filter(probs_t10, p=0.9)

    return {
        "tokens": TOKENS,
        "logits": LOGITS,
        "temperature_0_2": probs_t02,
        "temperature_1_0": probs_t10,
        "temperature_2_0": probs_t20,
        "top_k": probs_topk,
        "top_p": probs_topp,
    }


def print_summary(result):
    print("=" * 70)
    print("Single-step sampling distributions from fixed illustrative logits")
    print("=" * 70)
    print('Context: "The cat sat on the ___"')
    print("Context is a label only; logits are hand-set, not computed by a model.")
    print()
    for name in [
        "temperature_0_2",
        "temperature_1_0",
        "temperature_2_0",
        "top_k",
        "top_p",
    ]:
        probs = result[name]
        print(f"{name}: top token={result['tokens'][int(np.argmax(probs))]}")
    print("=" * 70)


def plot_results(result, output_path=OUTPUT_PATH):
    fig = plt.figure(figsize=(15, 8))
    fig.suptitle(
        'Single-step sampling: fixed illustrative logits (no model inference)\n'
        'Example context label: "The cat sat on the ___"',
        fontsize=13,
        fontweight="bold",
    )

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
    configs = [
        (result["temperature_0_2"], "Temperature = 0.2\n(Greedy-like)", "#1565C0"),
        (result["temperature_1_0"], "Temperature = 1.0\n(Standard)", "#2E7D32"),
        (result["temperature_2_0"], "Temperature = 2.0\n(More Random)", "#B71C1C"),
        (result["top_k"], "Top-k (k=3)\nOnly top 3 tokens", "#6A1B9A"),
        (result["top_p"], "Top-p (p=0.9)\nNucleus sampling", "#E65100"),
    ]

    for idx, (probs, title, color) in enumerate(configs):
        row, col = divmod(idx, 3)
        ax = fig.add_subplot(gs[row, col])
        colors = [color if p > 0 else "#EEEEEE" for p in probs]
        ax.bar(range(len(result["tokens"])), probs * 100, color=colors,
               edgecolor="white", linewidth=0.5)
        max_idx = int(np.argmax(probs))
        ax.bar(max_idx, probs[max_idx] * 100, color=color,
               edgecolor="#333", linewidth=1.5)
        ax.text(
            max_idx,
            probs[max_idx] * 100 + 0.5,
            f"{probs[max_idx] * 100:.1f}%",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
        ax.set_xticks(range(len(result["tokens"])))
        ax.set_xticklabels(result["tokens"], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Probability (%)", fontsize=8)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, max(probs) * 100 * 1.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    steps = [
        ("1", "Read prefix", "#E3F2FD"),
        ("2", "Model computes logits", "#BBDEFB"),
        ("3", "Choose sampling policy", "#90CAF9"),
        ("4", "Select next token", "#64B5F6"),
        ("5", "Append to prefix", "#42A5F5"),
        ("6", "Stop at EOS or repeat", "#1E88E5"),
    ]
    for i, (step, text, color) in enumerate(steps):
        y = 0.88 - i * 0.14
        ax6.add_patch(
            plt.Rectangle(
                (0.02, y - 0.06),
                0.96,
                0.11,
                facecolor=color,
                edgecolor="white",
                linewidth=1,
                transform=ax6.transAxes,
            )
        )
        ax6.text(
            0.06, y, step, transform=ax6.transAxes,
            fontsize=8, color="black", fontweight="bold", va="center"
        )
        ax6.text(0.28, y, text, transform=ax6.transAxes,
                 fontsize=8, color="black", va="center")
        if i < len(steps) - 1:
            ax6.annotate(
                "",
                xy=(0.5, y - 0.065),
                xytext=(0.5, y - 0.03),
                xycoords="axes fraction",
                textcoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="#555", lw=1.2),
            )
    ax6.set_title("Loop schematic (not executed here)", fontsize=9.5, fontweight="bold")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return Path(output_path)


def main():
    result = run_experiment()
    print_summary(result)
    output_path = plot_results(result)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
