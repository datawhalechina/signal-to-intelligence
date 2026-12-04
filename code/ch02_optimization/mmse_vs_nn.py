"""2.3：已知高斯模型的 MMSE 参考，与独立样本上的神经网络估计比较。"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

N_SAMPLES = 500
SNR_DB = 10
HIDDEN_SIZE = 16
LEARNING_RATE = 0.01
EPOCHS = 200
OUTPUT_PATH = Path(__file__).resolve().parents[2] / "assets/ch02_mmse_vs_nn.png"


def generate_signal(n_samples=N_SAMPLES, snr_db=SNR_DB, seed=42):
    rng = np.random.RandomState(seed)
    noise_power = 10 ** (-snr_db / 10)
    s_true = rng.randn(n_samples)
    noise = np.sqrt(noise_power) * rng.randn(n_samples)
    return s_true, noise, s_true + noise, noise_power


def mmse_estimate(y, signal_variance=1.0, noise_variance=0.1):
    """已知零均值独立高斯分布的条件均值；预测不接收测试真值。"""
    if signal_variance <= 0 or noise_variance <= 0:
        raise ValueError("variances must be positive")
    gain = signal_variance / (signal_variance + noise_variance)
    return {
        "gain": gain,
        "estimate": gain * np.asarray(y),
        "theoretical_mse": signal_variance * noise_variance / (signal_variance + noise_variance),
    }


class SimpleEstimatorNN:
    def __init__(self, input_dim=1, hidden_dim=HIDDEN_SIZE, output_dim=1, seed=42):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(input_dim, hidden_dim) * 0.1
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.randn(hidden_dim, output_dim) * 0.1
        self.b2 = np.zeros((1, output_dim))

    def forward(self, x):
        self.z1 = x @ self.W1 + self.b1
        self.a1 = np.tanh(self.z1)
        return self.a1 @ self.W2 + self.b2

    def loss_and_gradients(self, x, y):
        target = np.asarray(y).reshape(-1, 1)
        prediction = self.forward(x)
        if prediction.shape != target.shape:
            raise ValueError("this experiment uses one scalar target per sample")
        loss = float(np.mean((prediction - target)**2))
        dz2 = 2 * (prediction - target) / target.size
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (1 - self.a1**2)
        return loss, {
            "W2": self.a1.T @ dz2,
            "b2": np.sum(dz2, axis=0, keepdims=True),
            "W1": x.T @ dz1,
            "b1": np.sum(dz1, axis=0, keepdims=True),
        }

    def train(self, x, y, learning_rate=LEARNING_RATE, epochs=EPOCHS,
              validation=None):
        losses = [float(np.mean((self.predict(x) - y)**2))]
        self.validation_losses = []
        if validation is not None:
            vx, vy = validation
            self.validation_losses.append(float(np.mean((self.predict(vx) - vy)**2)))
        for _ in range(epochs):
            _, gradients = self.loss_and_gradients(x, y)
            for name, gradient in gradients.items():
                setattr(self, name, getattr(self, name) - learning_rate * gradient)
            losses.append(float(np.mean((self.predict(x) - y)**2)))
            if validation is not None:
                self.validation_losses.append(float(np.mean((self.predict(vx) - vy)**2)))
        return losses

    def predict(self, x):
        return self.forward(x).flatten()


def select_model(train, validation, learning_rates, epochs, hidden_size, seed):
    """每个候选使用相同初始化和更新预算，只用验证 MSE 选学习率。"""
    candidates = []
    for rate in learning_rates:
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("learning rates must be positive and finite")
        model = SimpleEstimatorNN(hidden_dim=hidden_size, seed=seed)
        losses = model.train(
            train["y"][:, None], train["s_true"], learning_rate=rate, epochs=epochs,
            validation=(validation["y"][:, None], validation["s_true"]),
        )
        candidates.append({
            "model": model, "learning_rate": rate, "losses": losses,
            "validation_losses": model.validation_losses,
            "validation_mse": model.validation_losses[-1],
        })
    if not candidates:
        raise ValueError("provide at least one candidate learning rate")
    best = min(candidates, key=lambda candidate: candidate["validation_mse"])
    return best, [
        {"learning_rate": item["learning_rate"], "validation_mse": item["validation_mse"]}
        for item in candidates
    ]


def run_experiment(seed=42, n_samples=N_SAMPLES, snr_db=SNR_DB, epochs=EPOCHS,
                   learning_rates=(0.005, 0.01, 0.05), validation_samples=250,
                   test_samples=500):
    if min(n_samples, validation_samples, test_samples) < 2 or epochs < 1:
        raise ValueError("each split needs at least two samples and epochs must be positive")
    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite")
    splits = {}
    for offset, (name, size) in enumerate((
        ("train", n_samples), ("validation", validation_samples), ("test", test_samples),
    )):
        truth, noise, observed, noise_power = generate_signal(size, snr_db, seed + offset)
        splits[name] = {"s_true": truth, "noise": noise, "y": observed, "seed": seed + offset}
    selected, candidates = select_model(
        splits["train"], splits["validation"], learning_rates, epochs, HIDDEN_SIZE, seed,
    )
    # 选型结束后，才在测试数据上预测与评价。真值只参与指标计算。
    metrics = {}
    predictions = {}
    for name, data in splits.items():
        reference = mmse_estimate(data["y"], noise_variance=noise_power)
        nn_prediction = selected["model"].predict(data["y"][:, None])
        predictions[name] = {"mmse": reference["estimate"], "nn": nn_prediction}
        metrics[name] = {
            "mmse": float(np.mean((reference["estimate"] - data["s_true"])**2)),
            "nn": float(np.mean((nn_prediction - data["s_true"])**2)),
        }
    test = splits["test"]
    return {
        "splits": splits, "metrics": metrics, "predictions": predictions,
        "model": selected["model"], "candidates": candidates,
        "s_true": test["s_true"], "noise": test["noise"], "y": test["y"],
        "noise_power": noise_power, "sigma_s_sq": 1.0, "sigma_n_sq": noise_power,
        "mmse_gain": reference["gain"], "theoretical_mse": reference["theoretical_mse"],
        "s_mmse": predictions["test"]["mmse"], "s_nn": predictions["test"]["nn"],
        "mse_mmse": metrics["test"]["mmse"], "mse_nn": metrics["test"]["nn"],
        # 兼容已有调用；这些字段均指独立测试集，不是选型分数。
        "snr_out_mmse": float(np.var(test["s_true"]) / metrics["test"]["mmse"]),
        "snr_out_nn": float(np.var(test["s_true"]) / metrics["test"]["nn"]),
        "hidden_size": HIDDEN_SIZE, "learning_rate": selected["learning_rate"],
        "epochs": epochs, "snr_db": snr_db, "losses_nn": selected["losses"],
        "validation_losses_nn": selected["validation_losses"],
    }


def print_summary(result):
    print("Known Gaussian MMSE reference vs learned NN; independent data splits")
    print("Reference knows population signal/noise variances; no test-truth calibration.")
    print("Split sizes:", {name: len(data["y"]) for name, data in result["splits"].items()})
    print("Learning-rate candidates (same initialization and update budget):", result["candidates"])
    print(f"Validation-selected learning rate: {result['learning_rate']}; updates: {result['epochs']}")
    for split, scores in result["metrics"].items():
        print(f"{split} MSE: reference={scores['mmse']:.6f}, NN={scores['nn']:.6f}")
    print(f"Reference population expected MSE: {result['theoretical_mse']:.6f}")
    print("A finite test score does not establish that NN beats the true conditional mean.")


def plot_results(result, output_path=OUTPUT_PATH):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    idx = slice(0, 100)
    for key, label in (("s_true", "Truth"), ("y", "Observation"),
                       ("s_mmse", "Known Gaussian MMSE"), ("s_nn", "NN")):
        ax.plot(result[key][idx], label=label, alpha=0.7)
    ax.set(title="Held-out test predictions", xlabel="Test sample", ylabel="Signal")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    ax.semilogy(result["losses_nn"], label="NN train MSE")
    ax.semilogy(result["validation_losses_nn"], label="NN validation MSE")
    ax.set(title="Selected model: no test curve in tuning", xlabel="Updates", ylabel="MSE")
    ax.legend()
    ax = axes[1, 0]
    for key, label in (("s_mmse", "Known Gaussian MMSE"), ("s_nn", "NN")):
        ax.hist(result[key] - result["s_true"], bins=30, density=True, alpha=0.5, label=label)
    ax.set(title="Held-out test errors", xlabel="Prediction - truth", ylabel="Density")
    ax.legend()
    ax = axes[1, 1]
    names = list(result["metrics"])
    x = np.arange(len(names))
    for offset, method, label in ((-0.18, "mmse", "Known Gaussian MMSE"), (0.18, "nn", "NN")):
        ax.bar(x + offset, [result["metrics"][name][method] for name in names], 0.36, label=label)
    ax.axhline(result["theoretical_mse"], color="black", linestyle="--", label="Population MMSE")
    ax.set(xticks=x, xticklabels=names, title="Same split, same MSE definition", ylabel="MSE")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-samples", type=int, default=N_SAMPLES)
    parser.add_argument("--snr-db", type=float, default=SNR_DB)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    result = run_experiment(seed=args.seed, n_samples=args.train_samples,
                            snr_db=args.snr_db, epochs=args.epochs)
    print_summary(result)
    print(f"Figure saved to: {plot_results(result, args.output)}")


if __name__ == "__main__":
    main()
