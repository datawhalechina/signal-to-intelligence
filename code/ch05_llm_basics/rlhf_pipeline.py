"""实验 5.5：偏好优化流程与合成监控曲线。

曲线只用于说明奖励与 KL 需要联合监控，不代表真实训练结果。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_PATH = Path("assets/ch05_rlhf_pipeline.png")


def run_experiment(seed=42):
    rng = np.random.RandomState(seed)
    steps = np.arange(0, 1000, 10)
    reward_curve = 2.0 + 2.4 * (1 - np.exp(-steps / 320))
    reward_curve += rng.normal(0, 0.08, steps.size)
    kl_curve = 0.15 + 1.1 * (1 - np.exp(-steps / 260))
    kl_curve += rng.normal(0, 0.04, steps.size)

    method_rows = [
        ("SFT", "demonstration answer", "token cross-entropy"),
        ("RM + RL", "preference + sampled answer", "reward with KL control"),
        ("DPO", "chosen/rejected pair", "relative log-probability"),
    ]
    evaluation_checks = [
        "task success",
        "blind preference + interval",
        "factuality",
        "safety + refusal error",
        "capability retention",
    ]
    return {
        "steps": steps,
        "reward_curve": reward_curve,
        "kl_curve": kl_curve,
        "method_rows": method_rows,
        "evaluation_checks": evaluation_checks,
    }


def plot_results(result, output_path=OUTPUT_PATH):
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    fig.suptitle(
        "Preference Optimization — Synthetic Monitoring Demo",
        fontsize=14,
        fontweight="bold",
    )

    axes[0].axis("off")
    axes[0].set_title("Training objectives are different")
    for index, (name, data, objective) in enumerate(result["method_rows"]):
        y = 0.82 - index * 0.26
        axes[0].text(
            0.04,
            y,
            name,
            fontsize=11,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#E0E7FF", "edgecolor": "#818CF8"},
        )
        axes[0].text(0.30, y + 0.02, f"data: {data}", fontsize=9.5)
        axes[0].text(0.30, y - 0.06, f"objective: {objective}", fontsize=9.5, color="#526076")

    reward_axis = axes[1]
    kl_axis = reward_axis.twinx()
    reward_line, = reward_axis.plot(
        result["steps"], result["reward_curve"], color="#1565C0", label="synthetic reward"
    )
    kl_line, = kl_axis.plot(
        result["steps"],
        result["kl_curve"],
        color="#E65100",
        linestyle="--",
        label="synthetic KL",
    )
    reward_axis.set_xlabel("Training step")
    reward_axis.set_ylabel("Reward (illustrative)", color="#1565C0")
    kl_axis.set_ylabel("KL (illustrative)", color="#E65100")
    reward_axis.set_title("Reward alone is not an acceptance test")
    reward_axis.legend([reward_line, kl_line], [reward_line.get_label(), kl_line.get_label()], fontsize=8)
    reward_axis.grid(True, alpha=0.2)

    axes[2].axis("off")
    axes[2].set_title("Independent evaluation still required")
    for index, item in enumerate(result["evaluation_checks"], start=1):
        axes[2].text(
            0.08,
            0.86 - (index - 1) * 0.16,
            f"{index}. {item}",
            fontsize=10.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F1F5F9", "edgecolor": "#94A3B8"},
        )

    fig.text(
        0.5,
        0.01,
        "All curves are synthetic. Higher reward or lower training loss does not prove usefulness, truthfulness, or safety.",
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
    print("Synthetic preference-optimization monitoring demo")
    print(f"Saved: {plot_results(result)}")


if __name__ == "__main__":
    main()
