"""Train a small projector on frozen synthetic attribute features (not CLIP).

Run from the repository root: python -m projects.image_text_retrieval.alignment_training
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import build_dataset
from .encoders import encode_captions, encode_images
from projects.retrieval_metrics import evaluate_retrieval


def normalize(values):
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Projection produced a zero vector.")
    return values / norms


def contrastive_loss_and_gradient(x, text, weight, temperature=0.2, positive_mask=None):
    """Symmetric CE with uniform positive targets; text features stay frozen.

    The default is the original square diagonal target. A rectangular gallery or
    multiple positives requires an explicit binary relevance matrix. This is not
    the alternative objective that maximizes the sum of positive probabilities.
    """
    x, text, weight = (np.asarray(value, dtype=float) for value in (x, text, weight))
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Use a finite positive temperature.")
    if (
        x.ndim != 2 or text.ndim != 2 or weight.ndim != 2
        or min(len(x), len(text)) < 2
        or weight.shape != (x.shape[1], text.shape[1])
    ):
        raise ValueError("Use compatible feature/weight matrices and at least two queries per side.")
    if not all(np.isfinite(value).all() for value in (x, text, weight)):
        raise ValueError("Features and weights must be finite.")
    if positive_mask is None:
        if len(x) != len(text):
            raise ValueError("Rectangular batches require an explicit positive_mask.")
        positive_mask = np.eye(len(x), dtype=bool)
    positive_mask = np.asarray(positive_mask)
    if (positive_mask.shape != (len(x), len(text))
            or not np.isin(positive_mask, [0, 1]).all()):
        raise ValueError("positive_mask must be a binary image-by-text matrix.")
    positives = positive_mask.astype(float)
    if np.any(positives.sum(axis=1) == 0) or np.any(positives.sum(axis=0) == 0):
        raise ValueError("Every image and text query must have at least one positive.")
    row_target = positives / positives.sum(axis=1, keepdims=True)
    col_target = positives / positives.sum(axis=0, keepdims=True)
    raw = x @ weight
    visual = normalize(raw)
    text = normalize(text)
    logits = visual @ text.T / temperature
    shifted_row = logits - logits.max(axis=1, keepdims=True)
    shifted_col = logits - logits.max(axis=0, keepdims=True)
    log_row = shifted_row - np.log(np.exp(shifted_row).sum(axis=1, keepdims=True))
    log_col = shifted_col - np.log(np.exp(shifted_col).sum(axis=0, keepdims=True))
    loss = -0.5 * (np.sum(row_target * log_row) / len(x)
                   + np.sum(col_target * log_col) / len(text))
    ds = 0.5 * ((np.exp(log_row) - row_target) / len(x)
                + (np.exp(log_col) - col_target) / len(text)) / temperature
    dv = ds @ text
    draw = (dv - visual * (dv * visual).sum(axis=1, keepdims=True)) / np.linalg.norm(
        raw, axis=1, keepdims=True)
    return float(loss), x.T @ draw


def prepare_data(seed=42):
    images, captions, relevance = build_dataset()
    visual, text = encode_images(images), encode_captions(captions)
    # A fixed orthogonal change of coordinates prevents direct attribute matching.
    # It is not learned, and is shared by train/validation/test preprocessing.
    rotation, _ = np.linalg.qr(np.random.RandomState(seed + 1).normal(size=(8, 8)))
    visual = visual @ rotation
    order = np.random.RandomState(seed + 2).permutation(len(images))
    splits = dict(zip(("train", "validation", "test"), np.split(order, [12, 15])))
    return visual, text, relevance, splits, images, captions


def fit_projector(train_x, train_text, validation_x, validation_text, seed=42, steps=300, learning_rate=0.1):
    if steps < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Use positive steps and a finite positive learning rate.")
    initial = np.random.RandomState(seed + 3).normal(0, 0.2, (train_x.shape[1], train_text.shape[1]))
    weight = initial.copy()
    history = []
    best_loss, selected_step, best = float("inf"), 0, initial.copy()
    for step in range(steps + 1):
        train_loss, gradient = contrastive_loss_and_gradient(train_x, train_text, weight)
        validation_loss, _ = contrastive_loss_and_gradient(validation_x, validation_text, weight)
        if not np.isfinite(train_loss) or not np.isfinite(validation_loss):
            raise ValueError("Non-finite loss; reduce the learning rate.")
        history.append({"step": step, "train_loss": train_loss, "validation_loss": validation_loss})
        if validation_loss < best_loss:
            best_loss, selected_step, best = validation_loss, step, weight.copy()
        if step < steps:
            weight -= learning_rate * gradient
    return initial, best, selected_step, history


def score_split(scores, relevance, image_ids, images, captions):
    caption_ids = np.flatnonzero(relevance[image_ids].any(axis=0))
    forward = evaluate_retrieval(scores[image_ids], relevance[image_ids])
    backward = evaluate_retrieval(scores[:, caption_ids].T, relevance[:, caption_ids].T)
    examples = []
    for row, image_index in enumerate(image_ids):
        ranking = forward.ranked_candidate_indices[row]
        negative = next(int(j) for j in ranking if not relevance[image_index, j])
        positive = next(int(j) for j in ranking if relevance[image_index, j])
        examples.append({"image_id": images[image_index].image_id,
                         "first_positive_rank": int(forward.first_relevant_ranks[row]),
                         "top_caption": captions[int(ranking[0])].text,
                         "hard_negative": captions[negative].text,
                         "positive_minus_negative": float(scores[image_index, positive] - scores[image_index, negative])})
    return {"image_to_text": forward.metrics, "text_to_image": backward.metrics, "examples": examples}


def run_experiment(seed=42, steps=300, learning_rate=0.1):
    x, text, relevance, splits, images, captions = prepare_data(seed)
    train, validation = splits["train"], splits["validation"]
    # Only exact captions enter the loss; paraphrases remain grouped with their image.
    initial, selected, selected_step, history = fit_projector(
        x[train], text[2 * train], x[validation], text[2 * validation],
        seed=seed, steps=steps, learning_rate=learning_rate)
    before, after = normalize(x @ initial) @ text.T, normalize(x @ selected) @ text.T
    first_loss, first_gradient = contrastive_loss_and_gradient(x[train], text[2 * train], initial)
    report = {"data_kind": "synthetic_rule_features_with_learned_projector",
              "training_pairing": "one exact caption per image; square diagonal target",
              "seed": seed, "steps": steps, "learning_rate": learning_rate, "temperature": 0.2,
              "trainable_parameters": int(selected.size), "selected_step": selected_step,
              "selection_rule": "minimum validation contrastive loss; test not used",
              "split_image_indices": {name: ids.tolist() for name, ids in splits.items()},
              "split_image_ids": {name: [images[i].image_id for i in ids] for name, ids in splits.items()},
              "gallery": {"image_count": len(images), "caption_count": len(captions)},
              "parameter_change_norm": float(np.linalg.norm(selected - initial)),
              "history": history, "initial_weight": initial.tolist(), "selected_weight": selected.tolist(),
              "first_step": {"weight_before": initial.tolist(), "gradient": first_gradient.tolist(),
                             "weight_after": (initial - learning_rate * first_gradient).tolist(),
                             "loss_before": first_loss},
              "test_before": score_split(before, relevance, splits["test"], images, captions),
              "test_after": score_split(after, relevance, splits["test"], images, captions)}
    return report, before, after


def plot_results(report, before, after, output_path):
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    history = report["history"]
    for name in ("train_loss", "validation_loss"):
        axes[0].plot([h["step"] for h in history], [h[name] for h in history],
                     label={"train_loss": "训练损失", "validation_loss": "验证损失"}[name])
    axes[0].axvline(report["selected_step"], linestyle="--", color="gray", label="选定更新")
    axes[0].set(xlabel="更新次数", ylabel="双向交叉熵", title="冻结特征，仅训练投影器")
    axes[0].legend()
    test = report["split_image_indices"]["test"]
    for ax, scores, label in zip(axes[1:], (before, after), ("训练前", "选定更新后")):
        im = ax.imshow(scores[test, ::2], vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
        ax.set(title=f"{label}：独立测试图像查询", xlabel="全部 18 条精确属性描述", ylabel="图像编号")
        ax.set_yticks(range(len(test)), test)
        ax.set_xticks(range(0, 18, 3))
        for row, i in enumerate(test):
            ax.plot(i, row, "ks", fillstyle="none", markersize=10)
    fig.subplots_adjust(wspace=0.4, right=0.88, bottom=0.18)
    colorbar_axis = fig.add_axes([0.91, 0.20, 0.012, 0.65])
    fig.colorbar(im, cax=colorbar_axis, label="余弦分数")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "outputs/alignment_training")
    parser.add_argument("--figure-path", type=Path, default=Path("assets/ch07_alignment_training.png"))
    args = parser.parse_args()
    report, before, after = run_experiment(args.seed, args.steps, args.learning_rate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez(args.output_dir / "scores.npz", before=before, after=after)
    print(f"Selected update {report['selected_step']}; parameter change {report['parameter_change_norm']:.4f}")
    for stage in ("test_before", "test_after"):
        print(stage, {direction: report[stage][direction]["recall_at_1"] for direction in ("image_to_text", "text_to_image")})
    print(plot_results(report, before, after, args.figure_path))


if __name__ == "__main__":
    main()
