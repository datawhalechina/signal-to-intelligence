"""合成随机过程：分布递推、平稳 AR(1) 与固定观测的 Kalman 校正。

导入不运行试验、不重置全局随机状态、不写图片。
"""
from pathlib import Path
import json

import numpy as np


OUTPUT_PATH = Path(__file__).resolve().parents[2] / "assets/ch01_stochastic_processes.png"


def positive_integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def transition_matrix(values):
    p = np.asarray(values, dtype=float)
    if (p.ndim != 2 or p.shape[0] == 0 or p.shape[0] != p.shape[1]
            or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("transition matrix must be finite, nonnegative and row stochastic")
    return p


def simulate_markov_chain(P, initial_state, n_steps, rng=None):
    p = transition_matrix(P)
    n_steps = positive_integer(n_steps, "n_steps", minimum=0)
    initial_state = positive_integer(initial_state, "initial_state", minimum=0)
    if initial_state >= len(p):
        raise ValueError("initial state outside matrix")
    rng = np.random.default_rng(42) if rng is None else rng
    states = [initial_state]
    for _ in range(n_steps):
        states.append(int(rng.choice(len(p), p=p[states[-1]])))
    return np.array(states)


def stationary_distribution(P):
    p = transition_matrix(P)
    matrix = np.vstack([p.T - np.eye(len(p)), np.ones(len(p))])
    rhs = np.r_[np.zeros(len(p)), 1.0]
    solution, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    if rank < len(p) or (solution < -1e-10).any():
        raise ValueError("unique stationary distribution required")
    solution = np.maximum(solution, 0)
    return solution / solution.sum()


def generate_ar_process(phi, n_samples, sigma=1.0, rng=None):
    """Stationary Gaussian AR(1); sigma is innovation standard deviation."""
    n_samples = positive_integer(n_samples, "n_samples")
    if not np.isfinite(phi) or abs(phi) >= 1 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("use |phi| < 1 and positive finite sigma")
    rng = np.random.default_rng(42) if rng is None else rng
    x = np.empty(n_samples)
    x[0] = rng.normal(scale=sigma / np.sqrt(1 - phi**2))
    for t in range(1, n_samples):
        x[t] = phi * x[t-1] + rng.normal(scale=sigma)
    return x


def compute_acf(x, max_lag=20):
    """Centered finite-record ACF, denominator N at every lag."""
    x = np.asarray(x, dtype=float)
    max_lag = positive_integer(max_lag, "max_lag", minimum=0)
    if x.ndim != 1 or not np.isfinite(x).all() or len(x) <= max_lag:
        raise ValueError("finite vector longer than max_lag required")
    centered = x - x.mean()
    energy = centered @ centered
    if energy <= 0:
        raise ValueError("ACF undefined for zero sample variance")
    return np.array([1.0] + [
        float(centered[:-lag] @ centered[lag:] / energy)
        for lag in range(1, max_lag + 1)
    ])


def scalar_matrix(value, name):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (1, 1) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite 1x1 matrix")
    return float(matrix[0, 0])


def kalman_filter(observations, A, C, Q, R, x0=0.0, P0=1.0):
    """Scalar filter. x0/P0 are the prior for s[0], before observing y[0].

    Returns posterior means/variances, prior means/variances. At t=0 only
    correct; at t>=1 first predict, then correct. No missing-observation mode.
    """
    y = np.asarray(observations, dtype=float)
    a, c, q, r = [scalar_matrix(value, name)
                   for value, name in zip((A, C, Q, R), ("A", "C", "Q", "R"))]
    if (y.ndim != 1 or not len(y) or not np.isfinite(y).all()
            or q < 0 or r <= 0 or not np.isfinite(x0)
            or not np.isfinite(P0) or P0 < 0):
        raise ValueError("finite observations, prior, Q>=0, R>0 and P0>=0 required")
    posterior, covariance, predicted, predicted_covariance = [np.empty(len(y)) for _ in range(4)]
    x, p = float(x0), float(P0)
    for t, observation in enumerate(y):
        x_pred, p_pred = (x, p) if t == 0 else (a*x, a*p*a + q)
        residual_variance = c*p_pred*c + r
        gain = p_pred*c / residual_variance
        x = x_pred + gain * (observation - c*x_pred)
        p = (1-gain*c)**2 * p_pred + gain**2 * r  # Scalar Joseph form.
        posterior[t], covariance[t] = x, p
        predicted[t], predicted_covariance[t] = x_pred, p_pred
    return posterior, covariance, predicted, predicted_covariance


def run_experiment(seed=42, n_time=100):
    n_time = positive_integer(n_time, "n_time", minimum=2)
    p = np.array([[.7, .2, .1], [.3, .4, .3], [.2, .3, .5]])
    stationary = stationary_distribution(p)
    distributions = [np.array([1., 0., 0.])]
    for _ in range(100):
        distributions.append(distributions[-1] @ p)
    rng = np.random.default_rng(seed)
    paths = [simulate_markov_chain(p, initial, 100, rng) for initial in range(3)]
    phis = [.3, .7, .95, -.7]
    # Common innovation draws isolate the effect of phi.
    ar = [generate_ar_process(phi, 500, rng=np.random.default_rng(seed+1)) for phi in phis]
    a, c, q, r = .9, 1., .1, 1.
    rng = np.random.default_rng(seed+2)
    truth, observations = np.empty(n_time), np.empty(n_time)
    truth[0] = rng.normal()
    observations[0] = c*truth[0] + rng.normal(scale=np.sqrt(r))
    for t in range(1, n_time):
        truth[t] = a*truth[t-1] + rng.normal(scale=np.sqrt(q))
        observations[t] = c*truth[t] + rng.normal(scale=np.sqrt(r))
    filters = {}
    for assumed_r in (.1, 1., 10.):
        mean, cov, prediction, prediction_cov = kalman_filter(
            observations, [[a]], [[c]], [[q]], [[assumed_r]])
        filters[assumed_r] = {
            "mean": mean, "covariance": cov, "prediction": prediction,
            "prediction_covariance": prediction_cov,
            "gain": prediction_cov*c / (c*prediction_cov*c + assumed_r),
            "innovation": observations - c*prediction,
            "mse": float(np.mean((mean-truth)**2)),
        }
    return {"seed": seed, "transition_matrix": p, "stationary": stationary,
            "distributions": np.array(distributions), "paths": paths,
            "phis": phis, "ar": ar, "truth": truth, "observations": observations,
            "filters": filters, "A": a, "C": c, "Q_true": q, "R_true": r}


def plot_results(result, output_path=OUTPUT_PATH):
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"],
                         "axes.unicode_minus": False}):
        fig, axes = plt.subplots(3, 3, figsize=(16, 12), constrained_layout=True)
        names = ["晴", "阴", "雨"]
        ax = axes[0, 0]
        for initial, states in enumerate(result["paths"]):
            ax.plot(states[:40], marker=".", alpha=.7, label=f"初始：{names[initial]}")
        ax.set(title="离散状态的一次随机路径", xlabel="步数", ylabel="状态")
        ax.set_yticks([0, 1, 2], names)
        ax.legend(fontsize=8)
        ax = axes[0, 1]
        for i, name in enumerate(names):
            ax.plot(result["distributions"][:, i], label=name)
            ax.axhline(result["stationary"][i], ls="--", alpha=.5)
        ax.set(title="分布递推：每个时刻的概率", xlabel="步数", ylabel="概率")
        ax.legend(fontsize=8)
        ax = axes[0, 2]
        im = ax.imshow(result["transition_matrix"], vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks([0, 1, 2], names)
        ax.set_yticks([0, 1, 2], names)
        ax.set(title="行：当前状态；列：下一状态", xlabel="下一状态", ylabel="当前状态")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f'{result["transition_matrix"][i,j]:.1f}', ha="center", va="center")
        fig.colorbar(im, ax=ax)
        for ax, idx in zip(axes[1, :2], (1, 3)):
            ax.plot(result["ar"][idx][:100])
            ax.set(title=f'平稳初始化 AR(1)：系数 {result["phis"][idx]}',
                   xlabel="样本索引", ylabel="数值")
        ax = axes[1, 2]
        for phi, values in zip(result["phis"], result["ar"]):
            line, = ax.plot(compute_acf(values, 20), label=f"样本：{phi}")
            ax.plot(phi**np.arange(21), "--", color=line.get_color(), alpha=.6)
        ax.set(title="实线：有限样本 ACF；虚线：理论", xlabel="滞后", ylabel="相关系数")
        ax.legend(fontsize=8)
        baseline = result["filters"][1.]
        ax = axes[2, 0]
        ax.plot(result["truth"], label="真实状态")
        ax.scatter(np.arange(len(result["truth"])), result["observations"], s=7, alpha=.4, label="含噪观测")
        ax.plot(baseline["mean"], label="校正后估计")
        ax.set(title="固定同一条状态与观测", xlabel="时刻", ylabel="数值")
        ax.legend(fontsize=8)
        ax = axes[2, 1]
        rs = list(result["filters"])
        ax.bar([str(r) for r in rs], [result["filters"][r]["mse"] for r in rs])
        ax.set(title="只改变滤波器假设的观测噪声", xlabel="假设 R（实际 R=1）", ylabel="此路径的估计 MSE")
        ax = axes[2, 2]
        ax.plot(baseline["innovation"], label="预测残差")
        bound = 2*np.sqrt(baseline["prediction_covariance"] + 1.)
        ax.fill_between(np.arange(len(bound)), -bound, bound, alpha=.2, label="模型内残差标准差的 2 倍")
        ax.set(title="预测残差与模型内不确定性", xlabel="时刻", ylabel="残差")
        ax.legend(fontsize=8)
        for ax in axes.flat:
            ax.grid(alpha=.2)
        fig.suptitle("合成过程：状态分布、历史相关与观测校正", fontsize=17)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=140)
        plt.close(fig)
    return output_path


def main():
    result = run_experiment()
    print(json.dumps({"data_kind": "synthetic_process_mechanism", "seed": result["seed"],
        "stationary_distribution": result["stationary"].tolist(),
        "observed_mse": float(np.mean((result["observations"]-result["truth"])**2)),
        "filter_mse_by_assumed_R": {str(r): row["mse"] for r, row in result["filters"].items()}},
        ensure_ascii=False, indent=2))
    print("Saved:", plot_results(result))


if __name__ == "__main__":
    main()
