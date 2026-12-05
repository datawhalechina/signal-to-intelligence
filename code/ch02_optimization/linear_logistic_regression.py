"""
实验2.1、2.5：最小训练流程与线性／逻辑回归
对应章节：第2章 - 优化算法与传统机器学习
目标：核对梯度更新、验证选型与测试评价，再比较连续值和类别概率预测。
使用 --workflow 运行训练流程；不带参数时保留原有回归可视化。
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

N_SAMPLES = 200
LEARNING_RATE = 0.01
EPOCHS = 100
OUTPUT_PATH = Path("assets/ch02_linear_logistic_regression.png")


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    small = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + small), small / (1 + small))


def _binary_data(x, y):
    """Normalize binary labels before arithmetic, avoiding unsigned wrap/broadcast."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if x.ndim != 2 or not all(x.shape) or y.shape != (len(x), 1):
        raise ValueError("Expected nonempty X (n, d) and binary y (n,) or (n, 1).")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected finite features and binary labels 0 or 1.")
    return x, y


def _logistic_scores(x, w, b):
    w = np.asarray(w, dtype=float)
    if w.shape != (x.shape[1], 1) or np.ndim(b) != 0:
        raise ValueError("Expected weights (d, 1) and a scalar bias.")
    if not np.isfinite(w).all() or not np.isfinite(b):
        raise ValueError("Expected finite weights and bias.")
    return x @ w + b


def logistic_loss_and_gradients(x, y, w, b):
    """Binary cross-entropy from logits, with gradients of the same objective.

    Labels may have shape (n,) or (n, 1); predictions use (n, 1).
    The signed-margin form avoids
    probability clipping and cancellation for large, correctly signed logits.
    """
    x, y = _binary_data(x, y)
    logits = _logistic_scores(x, w, b)
    loss = np.logaddexp(0, (1 - 2 * y) * logits).mean()
    residual = sigmoid(logits) - y
    return float(loss), x.T @ residual / len(x), float(residual.mean())


def generate_linear_regression_data(n_samples=N_SAMPLES, noise_std=0.5, seed=42):
    rng = np.random.RandomState(seed)
    x = rng.randn(n_samples, 1)
    y = 2 * x + 1 + noise_std * rng.randn(n_samples, 1)
    return x, y


def linear_mse_and_gradients(x, y, w, b):
    """Mean squared error and its gradients on the supplied batch only."""
    residual = x @ w + b - y
    return (
        float(np.mean(residual**2)),
        2 * x.T @ residual / len(x),
        float(2 * np.mean(residual)),
    )


def train_linear_regression(x, y, learning_rate=LEARNING_RATE, epochs=EPOCHS, seed=42):
    rng = np.random.RandomState(seed + 1)
    w = rng.randn(1, 1) * 0.1
    b = 0.0
    losses = []

    for _ in range(epochs):
        loss, dw, db = linear_mse_and_gradients(x, y, w, b)
        losses.append(loss)

        w -= learning_rate * dw
        b -= learning_rate * db

    return w, b, losses


def run_training_workflow(seed=42, learning_rates=(0.001, 0.01, 0.1), steps=100, data=None):
    """Select a final-step model by validation MSE, then evaluate test data.

    All candidates share the split, zero initialization and update budget.
    No preprocessing is fitted, since this example uses one raw feature.
    """
    learning_rates = tuple(learning_rates)
    if (
        steps < 1
        or not learning_rates
        or any(not np.isfinite(rate) or rate <= 0 for rate in learning_rates)
    ):
        raise ValueError("Use positive finite learning rates and at least one update.")
    x, y = generate_linear_regression_data(n_samples=240, seed=seed) if data is None else data
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.shape != (len(x), 1) or len(x) < 5:
        raise ValueError("Expected X with shape (n, d), y with shape (n, 1), n >= 5.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Data must be finite.")
    indices = np.random.RandomState(seed + 10).permutation(len(x))
    train_end, validation_end = int(0.6 * len(x)), int(0.8 * len(x))
    splits = dict(
        zip(("train", "validation", "test"), np.split(indices, [train_end, validation_end]))
    )
    train, validation = splits["train"], splits["validation"]
    candidates = []
    for rate in learning_rates:
        w, b = np.zeros((x.shape[1], 1)), 0.0
        train_curve, validation_curve = [], []
        first_step = None
        for step in range(steps + 1):
            loss, dw, db = linear_mse_and_gradients(x[train], y[train], w, b)
            validation_loss = float(np.mean((x[validation] @ w + b - y[validation]) ** 2))
            if not np.isfinite(loss) or not np.isfinite(validation_loss):
                raise ValueError("Loss became non-finite; reduce the learning rate or steps.")
            train_curve.append(loss)
            validation_curve.append(validation_loss)
            if step == steps:
                break
            if step == 0:
                new_w, new_b = w - rate * dw, b - rate * db
                first_step = {
                    "w_before": w.ravel().tolist(),
                    "b_before": b,
                    "loss_before": loss,
                    "dw": dw.ravel().tolist(),
                    "db": db,
                    "w_after": new_w.ravel().tolist(),
                    "b_after": new_b,
                    "loss_after": linear_mse_and_gradients(x[train], y[train], new_w, new_b)[0],
                    "example": {
                        "sample_index": int(train[0]),
                        "x": x[train[0]].tolist(),
                        "target": float(y[train[0], 0]),
                        "prediction_before": float((x[train[:1]] @ w + b)[0, 0]),
                        "prediction_after": float((x[train[:1]] @ new_w + new_b)[0, 0]),
                    },
                }
            w, b = w - rate * dw, b - rate * db
        candidates.append(
            {
                "learning_rate": float(rate),
                "w": w.ravel().tolist(),
                "b": b,
                "train_mse": train_curve[-1],
                "validation_mse": validation_curve[-1],
                "train_curve": train_curve,
                "validation_curve": validation_curve,
                "first_step": first_step,
            }
        )
    selected_index = min(range(len(candidates)), key=lambda i: candidates[i]["validation_mse"])
    selected = candidates[selected_index]
    test = splits["test"]
    test_prediction = x[test] @ np.asarray(selected["w"]).reshape(-1, 1) + selected["b"]
    report = {
        "data_kind": "synthetic_linear_regression",
        "seed": seed,
        "steps": steps,
        "split_indices": {name: ids.tolist() for name, ids in splits.items()},
        "selection_rule": "minimum validation MSE after the fixed update budget",
        "candidates": candidates,
        "selected_index": selected_index,
        "test_mse": float(np.mean((test_prediction - y[test]) ** 2)),
        "test_predictions": test_prediction.ravel().tolist(),
        "test_targets": y[test].ravel().tolist(),
    }
    return report


def plot_training_workflow(report, output_path=Path("assets/ch02_training_workflow.png")):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for candidate in report["candidates"]:
        label = f"lr={candidate['learning_rate']:g}"
        axes[0].plot(candidate["train_curve"], label=label)
        axes[1].plot(candidate["validation_curve"], label=label)
    for ax, title in zip(
        axes[:2], ("Train: compute gradients", "Validation: select learning rate")
    ):
        ax.set(title=title, xlabel="Parameter updates", ylabel="MSE", yscale="log")
        ax.legend()
        ax.grid(alpha=0.3)
    axes[2].scatter(report["test_targets"], report["test_predictions"], s=22, alpha=0.7)
    bounds = [
        min(report["test_targets"] + report["test_predictions"]),
        max(report["test_targets"] + report["test_predictions"]),
    ]
    axes[2].plot(bounds, bounds, "k--", label="Prediction = target")
    axes[2].set(
        title=f"Selected model: test MSE={report['test_mse']:.4f}",
        xlabel="Test target",
        ylabel="Test prediction",
    )
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_logistic_regression_data(n_samples=N_SAMPLES, seed=42):
    rng = np.random.RandomState(seed + 2)
    x = rng.randn(n_samples, 2)
    y = (x[:, 0] + x[:, 1] > 0).astype(int).reshape(-1, 1)
    return x, y


def train_logistic_regression(x, y, learning_rate=LEARNING_RATE, epochs=EPOCHS, seed=42):
    x, y = _binary_data(x, y)
    rng = np.random.RandomState(seed + 3)
    w = rng.randn(x.shape[1], 1) * 0.1
    b = 0.0
    losses = []

    for _ in range(epochs):
        loss, dw, db = logistic_loss_and_gradients(x, y, w, b)
        losses.append(loss)

        w -= learning_rate * dw
        b -= learning_rate * db

    return w, b, losses


def classification_accuracy(x, y, w, b):
    x, y = _binary_data(x, y)
    y_pred = sigmoid(_logistic_scores(x, w, b))
    y_pred_class = (y_pred > 0.5).astype(int)
    return np.mean(y_pred_class == y)


def run_experiment(seed=42):
    x_lr, y_lr = generate_linear_regression_data(seed=seed)
    w_lr, b_lr, losses_lr = train_linear_regression(x_lr, y_lr, seed=seed)

    x_logistic, y_logistic = generate_logistic_regression_data(seed=seed)
    w_logistic, b_logistic, losses_logistic = train_logistic_regression(
        x_logistic,
        y_logistic,
        seed=seed,
    )
    accuracy = classification_accuracy(x_logistic, y_logistic, w_logistic, b_logistic)

    return {
        "X_lr": x_lr,
        "y_lr": y_lr,
        "w_lr": w_lr,
        "b_lr": b_lr,
        "losses_lr": losses_lr,
        "X_logistic": x_logistic,
        "y_logistic": y_logistic,
        "w_logistic": w_logistic,
        "b_logistic": b_logistic,
        "losses_logistic": losses_logistic,
        "accuracy": accuracy,
    }


def print_summary(result):
    print("=" * 70)
    print("Linear regression: minimize MSE with gradient descent")
    print("=" * 70)
    print(f"学习到的参数: w={result['w_lr'][0, 0]:.4f}, b={result['b_lr']:.4f}")
    print("真实参数: w=2.0000, b=1.0000")
    print(f"初始损失: {result['losses_lr'][0]:.6f}")
    final_mse, _, _ = linear_mse_and_gradients(
        result['X_lr'], result['y_lr'], result['w_lr'], result['b_lr']
    )
    print(f"更新后损失: {final_mse:.6f}")
    print()

    print("=" * 70)
    print("Logistic regression: minimize cross-entropy with gradient descent")
    print("=" * 70)
    print(f"学习到的参数: w={result['w_logistic'].flatten()}")
    print(f"初始损失: {result['losses_logistic'][0]:.6f}")
    final_cross_entropy, _, _ = logistic_loss_and_gradients(
        result['X_logistic'], result['y_logistic'],
        result['w_logistic'], result['b_logistic']
    )
    print(f"更新后损失: {final_cross_entropy:.6f}")
    print(f"训练分类准确率: {result['accuracy']:.4f}")
    print()


def plot_results(result, output_path=OUTPUT_PATH):
    x_lr = result["X_lr"]
    y_lr = result["y_lr"]
    w_lr = result["w_lr"]
    b_lr = result["b_lr"]
    x_logistic = result["X_logistic"]
    y_logistic = result["y_logistic"]
    w_logistic = result["w_logistic"]
    b_logistic = result["b_logistic"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.scatter(x_lr, y_lr, alpha=0.5, s=30, label="Data")
    x_line = np.linspace(x_lr.min(), x_lr.max(), 100).reshape(-1, 1)
    y_line = x_line @ w_lr + b_lr
    ax.plot(x_line, y_line, "r-", linewidth=2, label="Fitted Line")
    ax.set_xlabel("X")
    ax.set_ylabel("y")
    ax.set_title("Linear Regression")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(result["losses_lr"], "b-", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Linear Regression: Training Loss")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    h = 0.02
    x_min, x_max = x_logistic[:, 0].min() - 1, x_logistic[:, 0].max() + 1
    y_min, y_max = x_logistic[:, 1].min() - 1, x_logistic[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    z = sigmoid(np.c_[xx.ravel(), yy.ravel()] @ w_logistic + b_logistic)
    z = z.reshape(xx.shape)

    ax.contourf(xx, yy, z, levels=np.linspace(0, 1, 21), cmap="RdBu_r", alpha=0.6)
    ax.contour(xx, yy, z, levels=[0.5], colors="black", linewidths=1)
    ax.scatter(
        x_logistic[y_logistic.flatten() == 0, 0],
        x_logistic[y_logistic.flatten() == 0, 1],
        c="blue",
        marker="o",
        s=30,
        label="Class 0",
    )
    ax.scatter(
        x_logistic[y_logistic.flatten() == 1, 0],
        x_logistic[y_logistic.flatten() == 1, 1],
        c="red",
        marker="x",
        s=30,
        label="Class 1",
    )
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title("Logistic Regression: Decision Boundary")
    ax.legend()

    ax = axes[1, 1]
    ax.plot(result["losses_logistic"], "g-", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Logistic Regression: Training Loss")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workflow",
        action="store_true",
        help="Trace training, validation selection and test evaluation",
    )
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[0.001, 0.01, 0.1])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("data/generated/ch02_training_workflow/metrics.json"),
    )
    parser.add_argument(
        "--figure-path", type=Path, default=Path("assets/ch02_training_workflow.png")
    )
    args = parser.parse_args()
    if args.workflow:
        report = run_training_workflow(args.seed, args.learning_rates, args.steps)
        for index, candidate in enumerate(report["candidates"]):
            marker = " selected" if index == report["selected_index"] else ""
            print(
                f"lr={candidate['learning_rate']:g}: train MSE={candidate['train_mse']:.6f}, "
                f"validation MSE={candidate['validation_mse']:.6f}{marker}"
            )
        selected = report["candidates"][report["selected_index"]]
        print("First update of selected candidate:")
        print(json.dumps(selected["first_step"], ensure_ascii=False, indent=2))
        print(f"Selected model test MSE={report['test_mse']:.6f}")
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        args.report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"Report saved to: {args.report_path}")
        print(f"Figure saved to: {plot_training_workflow(report, args.figure_path)}")
        return
    result = run_experiment(seed=args.seed)
    print_summary(result)
    output_path = plot_results(result)
    print(f"Figure saved to: {output_path}")


if __name__ == "__main__":
    main()
