"""
实验3.2：CNN结构与特征提取
对应章节：第3章 - 深度学习快速通道
目标：在十类合成条纹图像上训练卷积层和分类层，不使用 MNIST。
文件名为历史入口；默认数据不包含手写数字。
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

EPOCHS = 5
BATCH_SIZE = 32
LEARNING_RATE = 0.01
IMG_SIZE = 28
NUM_CLASSES = 10
OUTPUT_PATH = Path("assets/ch03_mnist_cnn.png")
REPRESENTATION_PATH = Path("assets/ch03_representation_learning.png")
DEFAULT_REPORT_DIR = Path("data/generated/ch03_representation")


class SimpleCNN:
    def __init__(self, num_filters=16, kernel_size=3, seed=42):
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        rng = np.random.RandomState(seed)
        if not 1 <= kernel_size <= IMG_SIZE - 1:
            raise ValueError("kernel_size must leave at least one pooling window")
        self.conv1_filters = rng.randn(num_filters, kernel_size, kernel_size) * 0.1
        pooled_size = (IMG_SIZE - kernel_size + 1) // 2
        self.fc_weights = rng.randn(num_filters * pooled_size**2, NUM_CLASSES) * 0.03
        self.fc_bias = np.zeros((1, NUM_CLASSES))

    def relu(self, x):
        return np.maximum(0, x)

    def conv2d(self, x, filters):
        """CNN 惯用的互相关：不翻转核，步长 1，无 padding。"""
        windows = np.lib.stride_tricks.sliding_window_view(x, filters.shape[-2:], axis=(-2, -1))
        return np.einsum("bijuv,fuv->bfij", windows, filters, optimize=True)

    def max_pool(self, x, pool_size=2):
        """最大池化"""
        b, c, h, w = x.shape
        oh, ow = h // pool_size, w // pool_size
        patches = x[:, :, :oh * pool_size, :ow * pool_size].reshape(
            b, c, oh, pool_size, ow, pool_size
        ).transpose(0, 1, 2, 4, 3, 5).reshape(b, c, oh, ow, -1)
        self.pool_indices = patches.argmax(axis=-1)
        return patches.max(axis=-1)

    def forward(self, x):
        self.input = x
        self.conv1_out = self.conv2d(x, self.conv1_filters)
        self.conv1_out = self.relu(self.conv1_out)
        self.pool_out = self.max_pool(self.conv1_out, pool_size=2)
        batch_size = x.shape[0]
        self.flat = self.pool_out.reshape(batch_size, -1)
        self.logits = self.flat @ self.fc_weights + self.fc_bias
        return self.logits

    def loss_and_gradients(self, x, y):
        """平均交叉熵及其梯度；池化并列最大值取第一个。"""
        logits = self.forward(x)
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        loss = -log_probs[np.arange(len(y)), y].mean()
        dz = np.exp(log_probs)
        dz[np.arange(len(y)), y] -= 1
        dz /= len(y)
        gradients = {"fc_weights": self.flat.T @ dz, "fc_bias": dz.sum(axis=0, keepdims=True)}
        dp = (dz @ self.fc_weights.T).reshape(self.pool_out.shape)
        dc = np.zeros_like(self.conv1_out)
        for i in range(2):
            for j in range(2):
                dc[:, :, i:2 * dp.shape[2]:2, j:2 * dp.shape[3]:2] = (
                    dp * (self.pool_indices == i * 2 + j)
                )
        dc *= self.conv1_out > 0
        windows = np.lib.stride_tricks.sliding_window_view(x, (self.kernel_size,) * 2, axis=(-2, -1))
        gradients["conv1_filters"] = np.einsum("bijuv,bfij->fuv", windows, dc, optimize=True)
        return float(loss), gradients

    def predict(self, x):
        logits = self.forward(x)
        return np.argmax(logits, axis=1)


def generate_pattern_data(num_samples=1000, seed=42):
    """十类：五个位置的竖条或横条；独立噪声与小幅位移。"""
    rng = np.random.RandomState(seed)
    y = np.arange(num_samples) % NUM_CLASSES
    rng.shuffle(y)
    x = rng.normal(0.05, 0.05, (num_samples, IMG_SIZE, IMG_SIZE))
    for i, label in enumerate(y):
        position = 3 + 5 * (label % 5) + rng.randint(-1, 2)
        if label < 5:
            x[i, 2:-2, position:position + 2] += 0.85
        else:
            x[i, position:position + 2, 2:-2] += 0.85
    return np.clip(x, 0, 1), y


# 保留历史调用入口；新代码请使用能够说明数据性质的名字。
generate_mnist_like_data = generate_pattern_data


def train_cnn(
    x_train,
    y_train,
    num_filters=16,
    kernel_size=3,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    seed=42,
):
    model = SimpleCNN(num_filters=num_filters, kernel_size=kernel_size, seed=seed)
    if epochs < 1 or batch_size < 1 or len(x_train) < 1:
        raise ValueError("epochs, batch_size and sample count must be positive")
    rng = np.random.RandomState(seed)
    losses = []

    print("训练CNN...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch_loss, gradients = model.loss_and_gradients(x_train[indices], y_train[indices])
            for name, gradient in gradients.items():
                setattr(model, name, getattr(model, name) - learning_rate * gradient)
            epoch_loss += batch_loss * len(indices)
        epoch_loss /= len(x_train)
        losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}")

    return model, losses


def evaluate(model, x_train, y_train, x_test, y_test):
    y_pred_train = model.predict(x_train)
    y_pred_test = model.predict(x_test)
    train_acc = np.mean(y_pred_train == y_train)
    test_acc = np.mean(y_pred_test == y_test)
    return train_acc, test_acc


def classification_metrics(model, x, y):
    logits = model.forward(x)
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return {"cross_entropy": float(-log_probs[np.arange(len(y)), y].mean()),
            "accuracy": float(np.mean(logits.argmax(axis=1) == y))}


def probe_representation(model, sample):
    logits = model.forward(sample[None])
    shifted = logits[0] - logits[0].max()
    return {"filters": model.conv1_filters.copy(),
            "feature_maps": model.conv1_out[0].copy(),
            "pooled": model.pool_out[0].copy(),
            "probabilities": np.exp(shifted) / np.exp(shifted).sum()}


def run_experiment(
    seed=42,
    train_samples=1000,
    test_samples=200,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    num_filters=16,
    kernel_size=3,
):
    x_train, y_train = generate_pattern_data(num_samples=train_samples, seed=seed)
    x_test, y_test = generate_pattern_data(num_samples=test_samples, seed=seed + 1)
    initial = SimpleCNN(num_filters=num_filters, kernel_size=kernel_size, seed=seed)
    parameter_names = ("conv1_filters", "fc_weights", "fc_bias")
    initial_parameters = {name: getattr(initial, name).copy() for name in parameter_names}
    initial_metrics = {"train": classification_metrics(initial, x_train, y_train),
                       "test": classification_metrics(initial, x_test, y_test)}
    initial_probe = probe_representation(initial, x_test[0])
    model, losses = train_cnn(
        x_train,
        y_train,
        num_filters=num_filters,
        kernel_size=kernel_size,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
    )
    train_acc, test_acc = evaluate(model, x_train, y_train, x_test, y_test)
    final_metrics = {"train": classification_metrics(model, x_train, y_train),
                     "test": classification_metrics(model, x_test, y_test)}
    trained_probe = probe_representation(model, x_test[0])

    return {
        "data_kind": "synthetic_stripes_not_mnist",
        "X_train": x_train,
        "y_train": y_train,
        "X_test": x_test,
        "y_test": y_test,
        "model": model,
        "losses": losses,
        "train_acc": train_acc,
        "test_acc": test_acc,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "train_samples": train_samples,
        "test_samples": test_samples,
        "initial_parameters": initial_parameters,
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "initial_probe": initial_probe,
        "trained_probe": trained_probe,
        "parameter_changes": {name: float(np.linalg.norm(getattr(model, name) - initial_parameters[name]))
                              for name in parameter_names},
    }


def plot_representation_change(result, output_path=REPRESENTATION_PATH):
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    before, after = result["initial_probe"], result["trained_probe"]
    kernel_limit = max(np.abs(before["filters"][0]).max(), np.abs(after["filters"][0]).max(), 1e-8)
    map_limit = max(before["feature_maps"][0].max(), after["feature_maps"][0].max(), 1e-8)
    for row, (name, probe) in enumerate((("Initial", before), ("Trained", after))):
        axes[row, 0].imshow(result["X_test"][0], cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(f"{name}: same test sample, label {result['y_test'][0]}")
        axes[row, 1].imshow(probe["filters"][0], cmap="RdBu", vmin=-kernel_limit, vmax=kernel_limit)
        axes[row, 1].set_title("Filter 0: shared color scale")
        axes[row, 2].imshow(probe["feature_maps"][0], cmap="viridis", vmin=0, vmax=map_limit)
        axes[row, 2].set_title("ReLU map 0: shared color scale")
        for col in range(3):
            axes[row, col].axis("off")
        axes[row, 3].bar(np.arange(NUM_CLASSES), probe["probabilities"])
        axes[row, 3].set(title="Class probabilities", xlabel="Class", ylim=(0, 1))
        axes[row, 3].set_xticks(np.arange(NUM_CLASSES))
    fig.suptitle("Same held-out input before/after training; all convolution and head parameters updated")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return output_path


def print_summary(result):
    model = result["model"]
    print()
    print("=" * 70)
    print("Synthetic stripe classification (not MNIST); convolution + head both trained")
    print("=" * 70)
    print("模型配置:")
    print(f"  卷积核数: {model.num_filters}")
    print(f"  卷积核大小: {model.kernel_size}x{model.kernel_size}")
    print(f"  训练轮数: {result['epochs']}")
    print(f"  批大小: {result['batch_size']}")
    print()
    print("性能指标:")
    print(f"  训练准确率: {result['train_acc']:.4f}")
    print(f"  测试准确率: {result['test_acc']:.4f}")
    print(f"  最终损失: {result['losses'][-1]:.4f}")
    print()
    print("卷积核统计:")
    print(f"  卷积核形状: {model.conv1_filters.shape}")
    print(
        f"  卷积核范围: "
        f"[{model.conv1_filters.min():.4f}, {model.conv1_filters.max():.4f}]"
    )
    print(f"  卷积核均值: {model.conv1_filters.mean():.4f}")
    print()
    print("=" * 70)


def plot_results(result, output_path=OUTPUT_PATH):
    model = result["model"]
    x_train = result["X_train"]
    losses = result["losses"]

    fig, axes = plt.subplots(3, 2, figsize=(12, 12))

    ax = axes[0, 0]
    ax.plot(np.arange(1, len(losses) + 1), losses, "b-", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.imshow(x_train[0], cmap="gray")
    ax.set_title(f"Synthetic stripe, class {result['y_train'][0]} (not a digit)")
    ax.axis("off")

    for idx in range(min(3, model.num_filters)):
        row = 1 + idx // 2
        col = idx % 2
        ax = axes[row, col]
        kernel = model.conv1_filters[idx]
        limit = max(np.abs(model.conv1_filters).max(), 1e-8)
        ax.imshow(kernel, cmap="RdBu", vmin=-limit, vmax=limit)
        ax.set_title(f"Filter {idx}")
        ax.axis("off")

    ax = axes[2, 1]
    ax.hist(
        model.conv1_filters.flatten(),
        bins=50,
        alpha=0.7,
        color="blue",
        edgecolor="black",
    )
    ax.set_xlabel("Weight Value")
    ax.set_ylabel("Frequency")
    ax.set_title("Conv Filter Weight Distribution")
    ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle(f"Trained CNN on synthetic stripes | held-out accuracy {result['test_acc']:.1%}")
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument(
        "--report-dir", type=Path,
        help="Save both figures, metrics.json, and probe.npz in this directory.",
    )
    args = parser.parse_args()
    report_dir = args.report_dir if args.report_dir is not None else DEFAULT_REPORT_DIR
    figure_path = OUTPUT_PATH
    representation_path = REPRESENTATION_PATH
    if args.report_dir is not None:
        figure_path = report_dir / OUTPUT_PATH.name
        representation_path = report_dir / REPRESENTATION_PATH.name

    result = run_experiment(epochs=args.epochs, learning_rate=args.learning_rate)
    print_summary(result)
    print(f"Figure saved to: {plot_results(result, figure_path)}")
    print(f"Representation figure: {plot_representation_change(result, representation_path)}")
    report = {key: result[key] for key in ("data_kind", "epochs", "batch_size", "learning_rate",
              "train_samples", "test_samples", "initial_metrics", "final_metrics", "parameter_changes")}
    report["seed"] = 42
    report["probe"] = {"test_index": 0, "target": int(result["y_test"][0]),
                       "initial_probabilities": result["initial_probe"]["probabilities"].tolist(),
                       "trained_probabilities": result["trained_probe"]["probabilities"].tolist()}
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez(report_dir / "probe.npz", input=result["X_test"][0],
             **{f"{stage}_{name}": value for stage in ("initial", "trained")
                for name, value in result[f"{stage}_probe"].items()})
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
