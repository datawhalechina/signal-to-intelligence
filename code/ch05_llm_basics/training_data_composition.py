"""实验 5.2：合成数据混合、固定预算消融与版本记录。

所有比例与指标均为教学用假设值，不对应任何真实模型配方。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_PATH = Path("assets/ch05_training_data_composition.png")


def run_experiment():
    source_labels = ["General web", "Books", "Code", "Domain", "Multilingual"]
    token_shares = np.array([42, 18, 14, 11, 15], dtype=float)

    variants = ["Baseline", "+ domain", "+ strict dedup", "+ synthetic"]
    target_metric = np.array([61, 69, 66, 71], dtype=float)
    guardrail_metric = np.array([73, 70, 75, 67], dtype=float)

    version_fields = [
        "source + license",
        "document/token counts",
        "cleaning rule version",
        "evaluation overlap check",
        "deletion history",
    ]
    return {
        "source_labels": source_labels,
        "token_shares": token_shares,
        "variants": variants,
        "target_metric": target_metric,
        "guardrail_metric": guardrail_metric,
        "version_fields": version_fields,
    }


def plot_results(result, output_path=OUTPUT_PATH):
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle(
        "Synthetic Data-Mixture Experiment — Fixed Budget",
        fontsize=14,
        fontweight="bold",
    )

    axes[0].pie(
        result["token_shares"],
        labels=result["source_labels"],
        autopct="%1.0f%%",
        startangle=120,
        wedgeprops={"edgecolor": "white"},
    )
    axes[0].set_title("Example sampling shares\n(measured in training tokens)")

    x = np.arange(len(result["variants"]))
    width = 0.36
    axes[1].bar(
        x - width / 2,
        result["target_metric"],
        width,
        label="target metric",
        color="#1565C0",
    )
    axes[1].bar(
        x + width / 2,
        result["guardrail_metric"],
        width,
        label="guardrail metric",
        color="#E65100",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(result["variants"], rotation=20, ha="right")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Synthetic score")
    axes[1].set_title("One change can help a target\nand hurt a guardrail")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, axis="y", alpha=0.2)

    axes[2].axis("off")
    axes[2].set_title("Minimum reproducibility record")
    for index, field in enumerate(result["version_fields"], start=1):
        axes[2].text(
            0.05,
            0.88 - (index - 1) * 0.15,
            f"{index}. {field}",
            fontsize=11,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "#E8F0FE",
                "edgecolor": "#90A4AE",
            },
        )

    fig.text(
        0.5,
        0.01,
        "Illustrative values only. A real mixture requires provenance, fixed-token ablations, and independent evaluation.",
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
    print(f"Token shares sum: {result['token_shares'].sum():.0f}%")
    print(f"Saved: {plot_results(result)}")


if __name__ == "__main__":
    main()
