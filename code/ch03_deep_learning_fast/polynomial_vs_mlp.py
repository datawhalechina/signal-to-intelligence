"""
实验3.1：多项式拟合 vs MLP
对应章节：第3章 - 深度学习快速通道
目标：对照同一正弦数据上的拟合结果，区分函数表示、训练配置与更新预算
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

N_TRAIN = 20
N_TEST = 100
POLY_DEGREES = [1, 3, 5, 9]
LAMBDA_REG = 0.01
OUTPUT_PATH = Path("assets/ch03_polynomial_vs_mlp.png")


def generate_data(n_train=N_TRAIN, n_test=N_TEST, seed=42):
    rng = np.random.RandomState(seed)
    x_train = np.linspace(0, 2 * np.pi, n_train)
    y_train = np.sin(x_train) + 0.3 * rng.randn(n_train)
    x_test = np.linspace(0, 2 * np.pi, n_test)
    y_test = np.sin(x_test)
    return x_train, y_train, x_test, y_test


def fit_polynomials(x_train, y_train, x_test, y_test, degrees=POLY_DEGREES, lambda_reg=LAMBDA_REG):
    poly_results = {}
    for degree in degrees:
        x_train_poly = np.vstack([x_train**i for i in range(degree + 1)]).T
        x_test_poly = np.vstack([x_test**i for i in range(degree + 1)]).T

        xtx = x_train_poly.T @ x_train_poly
        xty = x_train_poly.T @ y_train
        w = np.linalg.solve(xtx + lambda_reg * np.eye(degree + 1), xty)

        y_pred_train = x_train_poly @ w
        y_pred_test = x_test_poly @ w

        poly_results[degree] = {
            "w": w,
            "y_pred_train": y_pred_train,
            "y_pred_test": y_pred_test,
            "mse_train": np.mean((y_pred_train - y_train) ** 2),
            "mse_test": np.mean((y_pred_test - y_test) ** 2),
        }
    return poly_results


class SimpleNN:
    def __init__(self, input_dim, hidden_dim, output_dim, learning_rate=0.01, seed=None):
        rng = np.random.RandomState(seed) if seed is not None else np.random
        self.W1 = rng.randn(input_dim, hidden_dim) * 0.1
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.randn(hidden_dim, output_dim) * 0.1
        self.b2 = np.zeros((1, output_dim))
        self.lr = learning_rate

    def relu(self, x):
        return np.maximum(0, x)

    def relu_grad(self, x):
        return (x > 0).astype(float)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        return self.z2

    def backward(self, X, y, y_pred):
        m = X.shape[0]
        # train() 的损失对所有样本与输出维度取均值。
        dz2 = 2 * (y_pred - y) / y_pred.shape[1]
        dW2 = self.a1.T @ dz2 / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m

        da1 = dz2 @ self.W2.T
        dz1 = da1 * self.relu_grad(self.z1)
        dW1 = X.T @ dz1 / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    def train(self, X, y, epochs):
        losses = []
        for _ in range(epochs):
            y_pred = self.forward(X)
            loss = np.mean((y_pred - y) ** 2)
            losses.append(loss)
            self.backward(X, y, y_pred)
        return losses


def run_experiment(seed=42, epochs=200):
    """Train on noisy sine observations; evaluate against a clean reference grid."""
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    x_train, y_train, x_test, y_test = generate_data(seed=seed)
    poly_results = fit_polynomials(x_train, y_train, x_test, y_test)

    x_train_nn = x_train.reshape(-1, 1)
    x_test_nn = x_test.reshape(-1, 1)
    y_train_nn = y_train.reshape(-1, 1)
    y_test_nn = y_test.reshape(-1, 1)

    nn = SimpleNN(input_dim=1, hidden_dim=10, output_dim=1, learning_rate=0.1, seed=seed)
    nn_losses = nn.train(x_train_nn, y_train_nn, epochs=epochs)

    y_pred_nn_train = nn.forward(x_train_nn)
    y_pred_nn_test = nn.forward(x_test_nn)

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "poly_results": poly_results,
        "nn": nn,
        "nn_losses": nn_losses,
        "y_pred_nn_train": y_pred_nn_train,
        "y_pred_nn_test": y_pred_nn_test,
        "mse_nn_train": np.mean((y_pred_nn_train - y_train_nn) ** 2),
        "mse_nn_test": np.mean((y_pred_nn_test - y_test_nn) ** 2),
        "epochs": epochs,
    }


def run_budget_comparison(seed=42, budgets=(200, 2000)):
    """Prespecified budgets, same data/initialization; no test-based selection."""
    if not budgets or any(type(steps) is not int or steps < 1 for steps in budgets):
        raise ValueError("budgets must contain positive integer update counts")
    if len(set(budgets)) != len(budgets):
        raise ValueError("budgets must be distinct")
    runs = {steps: run_experiment(seed=seed, epochs=steps) for steps in budgets}
    first = next(iter(runs.values()))
    constant = float(np.mean(first["y_train"]))
    return {
        "seed": seed, "runs": runs, "constant_prediction": constant,
        "baseline_train_mse": float(np.mean((first["y_train"] - constant)**2)),
        "baseline_reference_mse": float(np.mean((first["y_test"] - constant)**2)),
        "evaluation_scope": "20 noisy sine training points; 100 clean reference points; no validation selection",
    }


def plot_budget_comparison(comparison, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    first = next(iter(comparison["runs"].values()))
    axes[0].scatter(first["x_train"], first["y_train"], label="Noisy training data", s=20)
    axes[0].plot(first["x_test"], first["y_test"], "k-", label="Clean sine reference")
    axes[0].axhline(comparison["constant_prediction"], color="gray", linestyle=":",
                    label="Training-mean baseline")
    for steps, result in comparison["runs"].items():
        axes[0].plot(result["x_test"], result["y_pred_nn_test"], "--", label=f"MLP: {steps} updates")
        axes[1].plot(np.arange(steps), result["nn_losses"], label=f"Budget {steps}")
    axes[0].set(title="Same samples and initialization", xlabel="x (radians)", ylabel="y")
    axes[1].axhline(comparison["baseline_train_mse"], color="gray", linestyle=":",
                    label="Training-mean MSE")
    axes[1].set(title="Training loss before each update", xlabel="Updates already applied", ylabel="MSE")
    labels = ["Train mean"] + [f"MLP\n{steps} updates" for steps in comparison["runs"]]
    values = [comparison["baseline_reference_mse"]] + [
        result["mse_nn_test"] for result in comparison["runs"].values()
    ]
    axes[2].bar(labels, values)
    axes[2].set(title="Clean-reference error (not noisy-test risk)", ylabel="MSE", ylim=(0, max(values) * 1.2))
    for index, value in enumerate(values):
        axes[2].text(index, value, f"{value:.4f}", ha="center", va="bottom")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


def print_summary(result):
    print("=" * 70)
    print("Polynomial Fit vs MLP")
    print("=" * 70)
    print(f"训练样本数: {len(result['x_train'])}")
    print(f"无噪参考点数: {len(result['x_test'])}")
    print("训练目标为带噪正弦观测；测试字段是无噪正弦参考网格，不是同分布带噪测试风险。")
    print()

    print("多项式拟合结果:")
    print("-" * 70)
    for degree in POLY_DEGREES:
        item = result["poly_results"][degree]
        print(
            f"阶数 {degree}: 训练MSE={item['mse_train']:.6f}, "
            f"无噪参考MSE={item['mse_test']:.6f}"
        )
    print()

    print("MLP 结果:")
    print("-" * 70)
    print("隐层维度: 10")
    print(f"训练MSE: {result['mse_nn_train']:.6f}")
    print(f"无噪参考MSE: {result['mse_nn_test']:.6f}")
    print()
    print("=" * 70)


def plot_results(result, output_path=OUTPUT_PATH):
    x_train = result["x_train"]
    y_train = result["y_train"]
    x_test = result["x_test"]
    y_test = result["y_test"]
    poly_results = result["poly_results"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.scatter(x_train, y_train, color="red", s=50, alpha=0.7, label="Training Data")
    ax.plot(x_test, y_test, "k-", linewidth=2, label="True Function")
    for degree in [1, 3, 9]:
        ax.plot(
            x_test,
            poly_results[degree]["y_pred_test"],
            linewidth=1.5,
            label=f"Poly Degree {degree}",
            alpha=0.8,
        )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Polynomial Fitting (Different Degrees)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    degrees_list = list(POLY_DEGREES)
    train_errors = [poly_results[d]["mse_train"] for d in degrees_list]
    test_errors = [poly_results[d]["mse_test"] for d in degrees_list]
    x_pos = np.arange(len(degrees_list))
    width = 0.35
    ax.bar(x_pos - width / 2, train_errors, width, label="Train MSE", alpha=0.8)
    ax.bar(x_pos + width / 2, test_errors, width, label="Clean-reference MSE", alpha=0.8)
    ax.set_xlabel("Polynomial Degree")
    ax.set_ylabel("MSE")
    ax.set_title("Noisy-Train vs Clean-Reference MSE")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(degrees_list)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    ax = axes[1, 0]
    ax.scatter(x_train, y_train, color="red", s=50, alpha=0.7, label="Training Data")
    ax.plot(x_test, y_test, "k-", linewidth=2, label="True Function")
    ax.plot(x_test, result["y_pred_nn_test"], "b-", linewidth=1.5, label="MLP Prediction")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("MLP Fitting (10 Hidden Units)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(result["nn_losses"], "b-", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("MLP Training Loss")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-comparison", action="store_true")
    args = parser.parse_args()
    if args.budget_comparison:
        comparison = run_budget_comparison()
        print(comparison["evaluation_scope"])
        print(f"Training-mean clean-reference MSE: {comparison['baseline_reference_mse']:.6f}")
        for steps, result in comparison["runs"].items():
            print(f"{steps} updates: train MSE={result['mse_nn_train']:.6f}, "
                  f"clean-reference MSE={result['mse_nn_test']:.6f}")
        path = plot_budget_comparison(comparison, "assets/ch03_mlp_training_budget.png")
        print(f"Figure saved to: {path}")
        return
    result = run_experiment()
    print_summary(result)
    output_path = plot_results(result)
    print(f"Figure saved to: {output_path}")


if __name__ == "__main__":
    main()
