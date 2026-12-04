"""
实验3.5：序列模型与一维信号处理
对应章节：第3章 - 深度学习快速通道
目标：对照固定卷积、固定递推、距离加权和内容相关的 Q/K/V 注意力。
所有参数均为教学设定，不比较训练后的模型性能。
"""

from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

TIME_STEPS = 200
OUTPUT_PATH = Path("assets/ch03_sequence_models.png")

_spec = spec_from_file_location(
    "sequence_attention_core", Path(__file__).resolve().parents[1] / "ch04_transformer/attention_core.py"
)
_core = module_from_spec(_spec)
_spec.loader.exec_module(_core)


def generate_signal(timesteps=TIME_STEPS, seed=42):
    rng = np.random.RandomState(seed)
    x = np.linspace(0, 4 * np.pi, timesteps)
    signal = 0.6 * np.sin(x) + 0.25 * np.sin(4 * x)
    signal = signal.copy()
    signal[80:90] += 0.8
    signal[145:150] -= 0.6
    signal += 0.05 * rng.randn(timesteps)
    return signal


def cnn_style_responses(signal):
    kernel_local = np.array([-1.0, 0.0, 1.0])
    kernel_smooth = np.array([0.25, 0.5, 0.25])
    edge_response = np.convolve(signal, kernel_local, mode="same")
    smooth_response = np.convolve(signal, kernel_smooth, mode="same")
    return edge_response, smooth_response


def rnn_style_state(signal, alpha=0.85):
    state = np.zeros(len(signal))
    previous = 0.0
    for t in range(len(signal)):
        state[t] = alpha * previous + (1 - alpha) * signal[t]
        previous = state[t]
    return state


def distance_weighted_summary(signal, window=25, decay=8, global_mix=0.3):
    """距离决定的固定权重，不是自注意力。"""
    summary = np.zeros(len(signal))
    for t in range(len(signal)):
        left = max(0, t - window)
        right = min(len(signal), t + window)
        local = signal[left:right]
        weights = np.exp(-np.abs(np.arange(left, right) - t) / decay)
        weights = weights / weights.sum()
        summary[t] = np.sum(local * weights)

    global_context = np.mean(signal)
    combined = (1 - global_mix) * summary + global_mix * global_context
    return summary, combined, global_context


def content_attention(signal, causal=False):
    """[幅度, 后向差分] 经固定投影得到 Q/K，V 为幅度。"""
    values = np.asarray(signal, dtype=float)
    features = np.column_stack((values, np.diff(values, prepend=values[0])))
    # 明确固定投影：不借助训练或未来统计量；幅度/变化相似的位置更易聚合。
    query = features * 2.0
    key = features * 2.0
    mask = _core.causal_mask(len(values)) if causal else None
    output, weights = _core.scaled_dot_product_attention(query, key, values[:, None], mask)
    return output[:, 0], weights


def run_experiment(seed=42):
    signal = generate_signal(seed=seed)
    cnn_edge, cnn_smooth = cnn_style_responses(signal)
    rnn_state = rnn_style_state(signal)
    distance_summary, distance_global, global_context = distance_weighted_summary(signal)
    attention_output, attention_weights = content_attention(signal)

    return {
        "signal": signal,
        "cnn_edge": cnn_edge,
        "cnn_smooth": cnn_smooth,
        "rnn_state": rnn_state,
        "distance_summary": distance_summary,
        "distance_global": distance_global,
        "attention_output": attention_output,
        "attention_weights": attention_weights,
        "global_context": global_context,
        "timesteps": len(signal),
    }


def print_summary(result):
    signal = result["signal"]
    print("=" * 70)
    print("Sequence Models and 1D Signal Processing")
    print("=" * 70)
    print(f"信号长度: {result['timesteps']}")
    print(f"信号均值: {signal.mean():.4f}")
    print(f"信号标准差: {signal.std():.4f}")
    print()
    print("模型直觉对比:")
    print("- 1D CNN: 更关注局部变化和模式")
    print("- RNN: 通过递推状态累积历史信息")
    print("- 距离加权: 权重只依赖相对位置，不依赖内容")
    print("- Q/K/V 注意力: 权重随幅度和后向差分变化；固定投影，未训练")
    print("默认注意力可看全序列，不能直接用于在线预测；causal=True 可屏蔽未来。")
    print("=" * 70)


def plot_results(result, output_path=OUTPUT_PATH):
    fig, axes = plt.subplots(5, 1, figsize=(12, 13))

    axes[0].plot(result["signal"], color="black", linewidth=1.8)
    axes[0].set_title("Input 1D Signal")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(result["cnn_edge"], label="Edge-like Kernel", color="tab:red")
    axes[1].plot(result["cnn_smooth"], label="Smoothing Kernel", color="tab:blue")
    axes[1].set_title("Fixed local convolution kernels (not trained)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(result["rnn_state"], color="tab:green")
    axes[2].set_title("Fixed exponential recurrence (not a trained RNN)")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(result["distance_global"], label="Fixed distance + mean", linestyle="--")
    axes[3].plot(result["attention_output"], label="Content-dependent Q/K/V", color="tab:purple")
    axes[3].set_title("Fixed distance weights vs content-dependent attention")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    axes[3].set_xlabel("Time Step")
    im = axes[4].imshow(result["attention_weights"], aspect="auto", cmap="viridis")
    axes[4].set_title("Content-dependent weights (fixed projection; bidirectional)")
    axes[4].set_xlabel("Key time step")
    axes[4].set_ylabel("Query time step")
    fig.colorbar(im, ax=axes[4], label="Weight")

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    result = run_experiment()
    print_summary(result)
    output_path = plot_results(result)
    print(f"Figure saved to: {output_path}")


if __name__ == "__main__":
    main()
