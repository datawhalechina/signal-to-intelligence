"""1.7：已知正弦模板的幅度系数估计，比较 LS/MLE、高斯后验与 CRB。

导入仅定义函数；执行脚本才运行重复试验并生成图片。
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_PATH = Path(__file__).resolve().parents[2] / "assets/ch01_parameter_estimation.png"


def estimate_amplitude(observations, template, noise_variance, prior_mean=1.0,
                       prior_variance=0.25):
    """y=A*h+w，w~N(0, sigma² I)，A~N(mu0, tau²)，A 可取任意实数。"""
    template = np.asarray(template, dtype=float)
    observations = np.asarray(observations, dtype=float)
    if template.ndim != 1 or template.size == 0:
        raise ValueError("template must be a nonempty vector")
    if observations.ndim < 1 or observations.shape[-1] != template.size:
        raise ValueError("observations must end in the template dimension")
    energy = np.sum(template**2)
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("template must have positive finite energy")
    if not np.isfinite(noise_variance) or noise_variance <= 0:
        raise ValueError("noise_variance must be positive and finite")
    if not np.isfinite(prior_variance) or prior_variance <= 0:
        raise ValueError("prior_variance must be positive and finite")
    projection = observations @ template
    ls = projection / energy
    posterior_variance = 1 / (energy / noise_variance + 1 / prior_variance)
    posterior_mean = posterior_variance * (
        projection / noise_variance + prior_mean / prior_variance
    )
    return {
        "ls": ls,
        "mle": ls.copy(),  # 同一未知量与高斯似然下，解析 MLE 就是 LS。
        "posterior_mean": posterior_mean,
        "posterior_variance": posterior_variance,
        "crb": noise_variance / energy,
    }


def error_statistics(estimates, truth):
    errors = np.asarray(estimates) - truth
    return {
        "bias": float(np.mean(errors)),
        "variance": float(np.var(errors)),
        "mse": float(np.mean(errors**2)),
    }


def run_experiment(n_samples=100, noise_variance=0.2, n_trials=5000, seed=42,
                   true_amplitude=2.0, prior_mean=1.0, prior_variance=0.25):
    if n_samples < 2 or n_trials < 2:
        raise ValueError("use at least two samples and two independent trials")
    if not np.isfinite(noise_variance) or noise_variance <= 0:
        raise ValueError("noise_variance must be positive and finite")
    time = np.arange(n_samples)
    # 频率为 cycles/sample；频率和相位都已知，不参与估计。
    template = np.sin(2 * np.pi * 0.1 * time + np.pi / 4)
    signal = true_amplitude * template
    rng = np.random.default_rng(seed)
    observations = signal + rng.normal(
        scale=np.sqrt(noise_variance), size=(n_trials, n_samples)
    )
    estimates = estimate_amplitude(observations, template, noise_variance,
                                   prior_mean, prior_variance)
    shrinkage = estimates["posterior_variance"] / estimates["crb"]
    bayes_bias = (1 - shrinkage) * (prior_mean - true_amplitude)
    return {
        **estimates,
        "time": time, "signal": signal, "observation": observations[0],
        "true_amplitude": true_amplitude, "noise_variance": noise_variance,
        "n_samples": n_samples, "n_trials": n_trials,
        "prior_mean": prior_mean, "prior_variance": prior_variance,
        "ls_statistics": error_statistics(estimates["ls"], true_amplitude),
        "bayes_statistics": error_statistics(estimates["posterior_mean"], true_amplitude),
        "bayes_theory_bias": bayes_bias,
        "bayes_theory_variance": shrinkage**2 * estimates["crb"],
        "bayes_theory_mse": shrinkage**2 * estimates["crb"] + bayes_bias**2,
    }


def plot_results(result, output_path=OUTPUT_PATH):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    ax.plot(result["time"], result["observation"], alpha=0.6, label="Noisy observation")
    ax.plot(result["time"], result["signal"], label="Known template x true coefficient")
    ax.set(title="Only the amplitude coefficient is unknown", xlabel="Sample", ylabel="Signal")
    ax.legend()
    ax = axes[0, 1]
    ax.hist(result["ls"], bins=35, alpha=0.5, label="LS = MLE")
    ax.hist(result["posterior_mean"], bins=35, alpha=0.5, label="Posterior mean")
    ax.axvline(result["true_amplitude"], color="black", linestyle="--", label="Fixed truth")
    ax.set(title=f"{result['n_trials']} independent noise trials", xlabel="Estimated coefficient", ylabel="Count")
    ax.legend()
    sweeps = (
        (axes[1, 0], "n_samples", [25, 50, 100, 200], "Number of samples"),
        (axes[1, 1], "noise_variance", [0.05, 0.1, 0.2, 0.4], "Noise variance"),
    )
    for ax, field, values, label in sweeps:
        base = {key: result[key] for key in (
            "n_samples", "noise_variance", "n_trials", "true_amplitude",
            "prior_mean", "prior_variance",
        )}
        experiments = [run_experiment(**{**base, field: value}) for value in values]
        ax.plot(values, [r["ls_statistics"]["variance"] for r in experiments], "o-", label="LS empirical variance")
        ax.plot(values, [r["crb"] for r in experiments], "k--", label="CRB (unbiased estimators)")
        ax.plot(values, [r["bayes_statistics"]["mse"] for r in experiments], "s-", label="Posterior mean MSE")
        ax.set(xlabel=label, ylabel="Squared coefficient error", title="Other settings fixed")
        ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.suptitle(f"Gaussian amplitude estimation; prior mean={result['prior_mean']}, truth={result['true_amplitude']}")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--noise-variance", type=float, default=0.2)
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    result = run_experiment(args.samples, args.noise_variance, args.trials, args.seed)
    print(f"Known frequency/phase; samples={args.samples}, trials={args.trials}")
    print(f"Truth={result['true_amplitude']}, prior mean={result['prior_mean']} (not equal to truth)")
    for key in ("ls_statistics", "bayes_statistics"):
        print(key, result[key])
    print(f"LS theoretical variance = CRB: {result['crb']:.6f}")
    print(f"Posterior variance (not repeated-trial variance): {result['posterior_variance']:.6f}")
    print("A biased posterior mean is not tested against the unbiased CRB.")
    print(f"Figure saved to {plot_results(result, args.output)}")


if __name__ == "__main__":
    main()
