"""实验 5.3：用稳定属性比较模型路线，不维护厂商排行榜。"""

from pathlib import Path

import matplotlib.pyplot as plt


OUTPUT_PATH = Path("assets/ch05_model_families_evolution.png")


def run_experiment():
    architectures = [
        ("Encoder", "bidirectional representation", "classification / retrieval"),
        ("Encoder–Decoder", "separate input/output paths", "translation / conditional generation"),
        ("Dense Decoder", "causal token generation", "dialogue / code / completion"),
        ("MoE Decoder", "routed active experts", "generation with routing trade-offs"),
    ]
    delivery_modes = [
        ("Self-hosted weights", "version control, data boundary", "hardware and operations"),
        ("Managed API", "fast integration, managed scaling", "provider policy and version changes"),
    ]
    evidence_dimensions = [
        "task quality + failure groups",
        "latency + throughput",
        "peak memory + fixed-load cost",
        "license + data handling",
        "model / prompt / runtime version",
    ]
    return {
        "architectures": architectures,
        "delivery_modes": delivery_modes,
        "evidence_dimensions": evidence_dimensions,
    }


def _draw_rows(ax, rows, colors):
    ax.axis("off")
    for index, (name, mechanism, use_case) in enumerate(rows):
        y = 0.86 - index * 0.21
        ax.text(
            0.03,
            y,
            name,
            fontsize=11,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": colors[index], "edgecolor": "white"},
        )
        ax.text(0.35, y + 0.02, mechanism, fontsize=9.5, color="#263238")
        ax.text(0.35, y - 0.06, use_case, fontsize=9, color="#607D8B")


def plot_results(result, output_path=OUTPUT_PATH):
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    fig.suptitle(
        "Model Selection: Structure, Delivery, and Evidence",
        fontsize=14,
        fontweight="bold",
    )

    axes[0].set_title("Architecture route")
    _draw_rows(axes[0], result["architectures"], ["#DBEAFE", "#E0E7FF", "#EDE9FE", "#FCE7F3"])

    axes[1].set_title("Delivery route")
    _draw_rows(axes[1], result["delivery_modes"], ["#DCFCE7", "#FFEDD5"])

    axes[2].axis("off")
    axes[2].set_title("Evidence required before selection")
    for index, item in enumerate(result["evidence_dimensions"], start=1):
        axes[2].text(
            0.05,
            0.86 - (index - 1) * 0.16,
            f"{index}. {item}",
            fontsize=10.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F1F5F9", "edgecolor": "#94A3B8"},
        )

    fig.text(
        0.5,
        0.01,
        "No vendor ranking is encoded here. Fill the evidence record with locked model versions and target-task measurements.",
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
    print(f"Architecture routes: {len(result['architectures'])}")
    print(f"Saved: {plot_results(result)}")


if __name__ == "__main__":
    main()
