"""
实验2.6：SVM与核方法
对应章节：第2章 - 优化算法与传统机器学习
目标：理解SVM的优化问题和核方法
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

N_SAMPLES = 100
OUTPUT_PATH = Path("assets/ch02_svm_kernel.png")


def generate_linear_svm_data(n_samples=N_SAMPLES, seed=42):
    rng = np.random.RandomState(seed)
    x_class0 = rng.randn(n_samples // 2, 2) + np.array([2, 2])
    x_class1 = rng.randn(n_samples // 2, 2) + np.array([-2, -2])
    x = np.vstack([x_class0, x_class1])
    y = np.hstack([np.ones(n_samples // 2), -np.ones(n_samples // 2)])
    return x, y


def linear_objective_gradient(x, y, w, b, regularization):
    """Mean hinge loss + lambda/2 ||w||²; choose zero subgradient at the hinge."""
    margins = 1 - y * (x @ w + b)
    active = margins > 0
    loss = np.maximum(0, margins).mean() + regularization * (w @ w) / 2
    gradient = -x[active].T @ y[active] / len(x) + regularization * w
    return float(loss), gradient, float(-y[active].sum() / len(x))


def kernel_objective_gradient(kernel, y, coefficients, b, regularization):
    """Mean hinge loss + lambda/2 beta.T K beta in the kernel expansion."""
    margins = 1 - y * (kernel @ coefficients + b)
    active = margins > 0
    loss = np.maximum(0, margins).mean() + regularization * (coefficients @ kernel @ coefficients) / 2
    gradient = -kernel.T @ (y * active) / len(y) + regularization * (kernel @ coefficients)
    return float(loss), gradient, float(-(y * active).sum() / len(y))


def train_linear_svm(x, y, learning_rate=0.01, c=None, epochs=100, seed=42, *, regularization=1.0):
    """The historical c argument is a lambda alias, not SVC.C."""
    if c is not None:
        if regularization != 1.0:
            raise ValueError("choose regularization or the legacy c alias")
        regularization = c
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("positive finite regularization required")
    rng = np.random.RandomState(seed + 1)
    w = rng.randn(x.shape[1]) * 0.1
    b = 0.0
    losses = []

    for _ in range(epochs):
        loss, grad_w, grad_b = linear_objective_gradient(x, y, w, b, regularization)
        losses.append(loss)

        w -= learning_rate * grad_w
        b -= learning_rate * grad_b

    return w, b, losses


def rbf_kernel(x1, x2, gamma=1.0):
    """计算RBF核矩阵"""
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("positive finite gamma required")
    sq_distances = np.sum((x1[:, np.newaxis, :] - x2[np.newaxis, :, :]) ** 2, axis=2)
    return np.exp(-gamma * sq_distances)


def generate_ring_data(n_per_class=50, seed=42):
    rng = np.random.default_rng(seed)
    inner, outer = rng.uniform(0, 2 * np.pi, (2, n_per_class))
    x_inner = np.column_stack([np.cos(inner), np.sin(inner)])
    x_outer = 3 * np.column_stack([np.cos(outer), np.sin(outer)])
    x_inner += rng.normal(0, .15, x_inner.shape)
    x_outer += rng.normal(0, .15, x_outer.shape)
    x = np.vstack([x_inner, x_outer])
    y = np.hstack([np.ones(n_per_class), -np.ones(n_per_class)])
    return x, y


def train_kernel_svm(
    x,
    y,
    gamma=0.5,
    learning_rate=0.001,
    epochs=100,
    regularization=0.01,
    seed=42,
):
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("positive finite regularization required")
    rng = np.random.RandomState(seed + 2)
    kernel = rbf_kernel(x, x, gamma=gamma)
    alpha = rng.randn(len(x)) * 0.01
    b = 0.0
    losses = []

    for _ in range(epochs):
        loss, dalpha, db = kernel_objective_gradient(kernel, y, alpha, b, regularization)
        losses.append(loss)

        alpha -= learning_rate * dalpha
        b -= learning_rate * db

    return alpha, b, losses, kernel


def classification_accuracy(x, y, w, b):
    y_pred = np.sign(x @ w + b)
    return np.mean(y_pred == y)


def kernel_accuracy(kernel, y, alpha, b):
    y_pred = np.sign(kernel @ alpha + b)
    return np.mean(y_pred == y)


def run_experiment(seed=42, regularization=.1, gamma=.5, epochs=300):
    x_svm, y_svm = generate_ring_data(seed=seed)
    w, b, losses_svm = train_linear_svm(x_svm, y_svm, regularization=regularization,
                                       epochs=epochs, learning_rate=.05, seed=seed)
    accuracy_svm = classification_accuracy(x_svm, y_svm, w, b)

    x_kernel, y_kernel = x_svm.copy(), y_svm.copy()
    alpha, b_kernel, losses_kernel, kernel = train_kernel_svm(
        x_kernel, y_kernel, seed=seed, regularization=regularization,
        gamma=gamma, epochs=epochs, learning_rate=.05)
    accuracy_kernel = kernel_accuracy(kernel, y_kernel, alpha, b_kernel)

    return {
        "data_kind": "synthetic_training_demo",
        "regularization": regularization,
        "gamma": gamma,
        "X_svm": x_svm,
        "y_svm": y_svm,
        "w": w,
        "b": b,
        "losses_svm": losses_svm,
        "accuracy_svm": accuracy_svm,
        "X_kernel": x_kernel,
        "y_kernel": y_kernel,
        "alpha": alpha,
        "b_kernel": b_kernel,
        "losses_kernel": losses_kernel,
        "accuracy_kernel": accuracy_kernel,
    }


def print_summary(result):
    print("=" * 70)
    print("Support Vector Machine: Maximum-Margin Classification")
    print("=" * 70)
    print(f"学习到的权重: w={result['w']}")
    print(f"偏置: b={result['b']:.4f}")
    print(f"训练准确率（不是独立测试）: {result['accuracy_svm']:.4f}")
    print()

    print("=" * 70)
    print("Kernel expansion: mean hinge + RKHS regularization")
    print("=" * 70)
    print(f"训练准确率（不是独立测试）: {result['accuracy_kernel']:.4f}")
    print()


def plot_results(result, output_path=OUTPUT_PATH):
    x_svm = result["X_svm"]
    y_svm = result["y_svm"]
    w = result["w"]
    b = result["b"]
    x_kernel = result["X_kernel"]
    y_kernel = result["y_kernel"]
    alpha = result["alpha"]
    b_kernel = result["b_kernel"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    h = 0.02
    x_min, x_max = x_svm[:, 0].min() - 1, x_svm[:, 0].max() + 1
    y_min, y_max = x_svm[:, 1].min() - 1, x_svm[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    z = np.sign(np.c_[xx.ravel(), yy.ravel()] @ w + b).reshape(xx.shape)

    ax.contourf(xx, yy, z, levels=[-2, 0, 2], colors=["lightcoral", "lightblue"], alpha=0.6)
    ax.scatter(
        x_svm[y_svm == 1, 0],
        x_svm[y_svm == 1, 1],
        c="blue",
        marker="o",
        s=30,
        label="Class +1",
    )
    ax.scatter(
        x_svm[y_svm == -1, 0],
        x_svm[y_svm == -1, 1],
        c="red",
        marker="x",
        s=30,
        label="Class -1",
    )
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title("Linear SVM")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(result["losses_svm"], "b-", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean hinge + regularization")
    ax.set_title("Linear: training objective")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    h = 0.05
    x_min, x_max = x_kernel[:, 0].min() - 1, x_kernel[:, 0].max() + 1
    y_min, y_max = x_kernel[:, 1].min() - 1, x_kernel[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    z_points = np.c_[xx.ravel(), yy.ravel()]
    k_test = rbf_kernel(z_points, x_kernel, gamma=result["gamma"])
    z = np.sign(k_test @ alpha + b_kernel).reshape(xx.shape)

    ax.contourf(xx, yy, z, levels=[-2, 0, 2], colors=["lightcoral", "lightblue"], alpha=0.6)
    ax.scatter(
        x_kernel[y_kernel == 1, 0],
        x_kernel[y_kernel == 1, 1],
        c="blue",
        marker="o",
        s=30,
        label="Class +1",
    )
    ax.scatter(
        x_kernel[y_kernel == -1, 0],
        x_kernel[y_kernel == -1, 1],
        c="red",
        marker="x",
        s=30,
        label="Class -1",
    )
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title("RBF kernel expansion (NumPy)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(result["losses_kernel"], "g-", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean hinge + RKHS regularization")
    ax.set_title("RBF expansion: training objective")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return output_path


def stratified_indices(y, seed=42):
    """Fixed 60/20/20 split by observation, with both labels in every group."""
    rng = np.random.default_rng(seed)
    groups = {name: [] for name in ("train", "validation", "test")}
    for label in np.unique(y):
        indices = rng.permutation(np.flatnonzero(y == label))
        a, b = int(.6 * len(indices)), int(.8 * len(indices))
        if not 0 < a < b < len(indices):
            raise ValueError("each label needs nonempty train/validation/test groups")
        for name, part in zip(groups, (indices[:a], indices[a:b], indices[b:])):
            groups[name].extend(part.tolist())
    return {name: np.asarray(indices, dtype=int) for name, indices in groups.items()}


def run_svc_comparison(seed=42):
    """Select each kernel's configuration on validation; score test only afterwards."""
    try:
        import sklearn
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
    except ImportError as exc:
        raise RuntimeError("SVC workflow requires: python -m pip install -e '.[classical]'") from exc
    x, y = generate_ring_data(n_per_class=100, seed=seed)
    split = stratified_indices(y, seed=seed)
    train, validation, test = (split[name] for name in ("train", "validation", "test"))
    candidates, fitted = [], []
    for kernel in ("linear", "rbf"):
        for c_value in (.1, 1., 10.):
            for gamma in ((None,) if kernel == "linear" else (.1, .5, 2.)):
                options = dict(kernel=kernel, C=c_value)
                if gamma is not None:
                    options["gamma"] = gamma
                model = make_pipeline(StandardScaler(), SVC(**options))
                model.fit(x[train], y[train])
                candidates.append(dict(kernel=kernel, C=c_value, gamma=gamma,
                    train_accuracy=float(model.score(x[train], y[train])),
                    validation_accuracy=float(model.score(x[validation], y[validation]))))
                fitted.append(model)
    selected, models = {}, {}
    for kernel in ("linear", "rbf"):
        indices = [i for i, row in enumerate(candidates) if row["kernel"] == kernel]
        chosen = max(indices, key=lambda i: candidates[i]["validation_accuracy"])
        model = fitted[chosen]
        svc, scaler = model.named_steps["svc"], model.named_steps["standardscaler"]
        selected[kernel] = dict(**candidates[chosen], candidate_index=chosen,
            test_accuracy=float(model.score(x[test], y[test])),
            support_count=int(svc.n_support_.sum()),
            support_ids=train[svc.support_].tolist(),
            scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist())
        models[kernel] = model
    report = dict(data_kind="measured_synthetic_svc", seed=seed, sklearn_version=sklearn.__version__,
        data=dict(x=x.tolist(), y=y.tolist()), split={k: v.tolist() for k, v in split.items()},
        candidates=candidates, selected=selected,
        selection="validation accuracy per kernel; first candidate on ties; test scored only after selection")
    return report, models


def plot_svc_comparison(report, models, path):
    x, y = np.asarray(report["data"]["x"]), np.asarray(report["data"]["y"])
    test = np.asarray(report["split"]["test"])
    gx, gy = np.meshgrid(np.linspace(x[:, 0].min() - .5, x[:, 0].max() + .5, 150),
                         np.linspace(x[:, 1].min() - .5, x[:, 1].max() + .5, 150))
    grid = np.column_stack((gx.ravel(), gy.ravel()))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, (kernel, model) in zip(axes, models.items()):
        axis.contourf(gx, gy, model.predict(grid).reshape(gx.shape), levels=[-2, 0, 2],
                      colors=["lightcoral", "lightblue"], alpha=.4)
        axis.scatter(x[:, 0], x[:, 1], c=y, cmap="coolwarm_r", s=15)
        axis.scatter(x[test, 0], x[test, 1], s=45, facecolors="none", edgecolors="black", label="Test")
        row = report["selected"][kernel]
        axis.set_title(f"{kernel}: C={row['C']}, gamma={row['gamma']}\n"
                       f"test={row['test_accuracy']:.3f}, support={row['support_count']}")
        axis.set_xlabel("Feature 1")
        axis.set_ylabel("Feature 2")
        axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regularization", type=float, default=.1)
    parser.add_argument("--gamma", type=float, default=.5)
    args = parser.parse_args()
    if args.workflow:
        if args.output_dir is None:
            parser.error("--workflow requires a new --output-dir")
        if args.output_dir.exists():
            raise FileExistsError("choose a new output directory")
        if args.regularization != .1 or args.gamma != .5:
            parser.error("--regularization/--gamma control the NumPy demo; workflow uses its fixed candidate grid")
        report, models = run_svc_comparison(seed=args.seed)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        plot_svc_comparison(report, models, args.output_dir / "comparison.png")
        fields = ("C", "gamma", "train_accuracy", "validation_accuracy", "test_accuracy", "support_count")
        print(json.dumps({name: {field: row[field] for field in fields}
                          for name, row in report["selected"].items()}, ensure_ascii=False, indent=2))
        print(f"Results saved to: {args.output_dir}")
    else:
        if args.output_dir is not None:
            parser.error("--output-dir is used with --workflow")
        result = run_experiment(seed=args.seed, regularization=args.regularization, gamma=args.gamma)
        print_summary(result)
        print(f"Figure saved to: {plot_results(result)}")


if __name__ == "__main__":
    main()
